"""A model read with ``device_map`` and bound to its method predicts as the
same checkpoint read without one: DLMKit's Transformer, the publisher-named
LLaDA, Dream, Nemotron-Labs-Diffusion, MDLM, BD3-LM, FLUNG 8B and
Nemotron-Labs-Sigma, SEDD (in both layouts), UDLM, Duo,
``EmbeddingDiffusionModel`` (Gaussian and FLUNG's flow) and ELF (its
encoder in memory), each with its method, from
``tests/support/bound_families.py``.

The reference, in the same process, on the CPU, in float32 and eval mode, is
the same saved model read without ``device_map``; every field of
``method.bind(model).predict(state)`` is compared bit for bit, each call given
its own copy of the state. Two maps are read for each model:
``device_map="cpu"``, and an explicit map that puts one block (the unit of
the model's ``_no_split_modules``) on the disk, with an offload folder. The
tests check that the weights (the offloaded ones read back through
Accelerate) are the same as the model's read whole and as the saved model's,
the dtype and the mode.

The last tests offload the first parameter, whose device transformers gives
as the model's, and sample from the bound models without naming a device.
Nemotron-Labs-Sigma is not among them: it refuses to read some of its weights
offloaded, and ``test_sigma_offload.py`` tests which and its sampler.

Only the CPU and the disk are exercised: this machine's tests see no GPU, so
a map over GPUs, a method on another device than the model's first
parameter and ``device_map="auto"`` across accelerators are not.
"""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import cpu_offload, disk_offload
from accelerate.hooks import ModelHook, SequentialHook, add_hook_to_module
from accelerate.utils.modeling import get_state_dict_offloaded_model
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import DiffusionMethod, elf_method
from dlmkit.models import TransformerModel
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, MDLM, SEDD
from dlmkit.models.ddit.modeling_udlm_duo import DUO, UDLM
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.elf.modeling_elf import ELF
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.models.flung.modeling_flung import FlungModel
from dlmkit.models.llada.modeling_llada import LLaDAModelLM
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import NemotronLabsSigmaModel
from dlmkit.samplers import (
    BlockDiffusionSampler,
    DreamSampler,
    FLUNGBlockSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
    Sampler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.baseline import inputs
from tests.support import bound_families as families
from tests.support import elf_checkpoint as layout
from tests.support.comparisons import FIELDS, assert_same
from tests.support.copies import on_copies

pytestmark = pytest.mark.filterwarnings("error")


CLASSES: dict[str, type[PreTrainedModel]] = {
    "transformer": TransformerModel,
    "llada": LLaDAModelLM,
    "dream": DreamModel,
    "nemotron": NemotronLabsDiffusionModel,
    "mdlm": MDLM,
    "bd3lm": BD3LM,
    "flung": FlungModel,
    "sigma": NemotronLabsSigmaModel,
    "sedd": SEDD,
    "sedd_uniform": SEDD,
    "sedd_noeos": BD3LM,
    "udlm": UDLM,
    "duo": DUO,
    "gaussian": EmbeddingDiffusionModel,
    "gaussian_velocity": EmbeddingDiffusionModel,
    "embedding_flow": EmbeddingDiffusionModel,
    "elf": ELF,
}

KINDS = sorted(CLASSES)


def model_of(kind: str) -> tuple[PreTrainedModel, DiffusionMethod]:
    """The family's model in eval mode, and its method."""
    bound = families.bound(kind)
    model = bound.network
    assert isinstance(model, CLASSES[kind])
    return model.eval(), bound.method


# One block on the disk, every other module on the CPU (the blocks are the
# units of each model's _no_split_modules).
DDIT_MAP = {
    "backbone.vocab_embed": "cpu",
    "backbone.rotary_emb": "cpu",
    "backbone.sigma_map": "cpu",
    "backbone.blocks.0": "cpu",
    "backbone.blocks.1": "disk",
    "backbone.output_layer": "cpu",
}
SCALARS = {"sampling_eps_min": "cpu", "sampling_eps_max": "cpu"}
"""BD3-LM's range, held by the model itself and not by a module. A map with
several places has to name it, and Accelerate warns of names that are not
modules' (:func:`read_with_map`)."""

UNPREFIXED_DDIT_MAP = {
    name.removeprefix("backbone."): place for name, place in DDIT_MAP.items()
}


def _embedding_map(*network: str) -> dict[str, str]:
    """The table on the CPU, and the modules of the network, of which block 1
    on the disk."""
    names = ["in_proj", "backbone.blocks.0", "backbone.blocks.1", *network]
    places = {f"network.{name}": "cpu" for name in names}
    return places | {"representation": "cpu", "network.backbone.blocks.1": "disk"}


DISK_MAPS: dict[str, dict[str, str]] = {
    "transformer": {
        "embedding": "cpu",
        "backbone.time_mlp": "cpu",
        "backbone.blocks.0": "cpu",
        "backbone.blocks.1": "disk",
        "backbone.out_norm": "cpu",
        "backbone.out_modulation": "cpu",
        "head": "cpu",
    },
    "llada": {
        "model.transformer.wte": "cpu",
        "model.transformer.blocks.0": "cpu",
        "model.transformer.blocks.1": "disk",
        "model.transformer.ln_f": "cpu",
        "model.transformer.ff_out": "cpu",
    },
    "dream": {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "disk",
        "model.norm": "cpu",
        "model.rotary_emb": "cpu",
        "lm_head": "cpu",
    },
    "nemotron": {
        "encoder.embed_tokens": "cpu",
        "encoder.layers.0": "cpu",
        "encoder.layers.1": "disk",
        "encoder.norm": "cpu",
        "encoder.rotary_emb": "cpu",
        "diffusion_head": "cpu",
    },
    "mdlm": DDIT_MAP,
    "bd3lm": DDIT_MAP | SCALARS,
    "flung": {
        "embed_table": "cpu",
        "self_cond_proj": "cpu",
        "time_embed": "cpu",
        "ref_time_embed": "cpu",
        "blocks.0": "cpu",
        "blocks.1": "disk",
        "output_head": "cpu",
    },
    "sigma": {
        "encoder.embed_tokens": "cpu",
        "encoder.layers.0": "cpu",
        "encoder.layers.1": "disk",
        "encoder.norm": "cpu",
        "encoder.rotary_emb": "cpu",
        "diffusion_head": "cpu",
        "replaid_input_linear": "cpu",
        "replaid_selfcond_linear": "cpu",
        "replaid_gamma_linear": "cpu",
        "replaid_embedding_matrix": "cpu",
        "gamma_bounds": "cpu",
    },
    "sedd": UNPREFIXED_DDIT_MAP,
    "sedd_uniform": UNPREFIXED_DDIT_MAP,
    "sedd_noeos": DDIT_MAP | SCALARS,
    "udlm": DDIT_MAP,
    "duo": DDIT_MAP,
    "gaussian": _embedding_map(
        "backbone.time_mlp",
        "backbone.out_norm",
        "backbone.out_modulation",
        "out_proj",
    ),
    "gaussian_velocity": _embedding_map(
        "backbone.sigma_map", "backbone.output_layer", "out_proj"
    ),
    "embedding_flow": _embedding_map(
        "backbone.sigma_map",
        "backbone.output_layer",
        "self_condition_proj",
        "head",
    ),
    # The encoder stays in memory.
    "elf": {
        **dict.fromkeys(
            [
                "t_emb_tokens",
                "self_cond_cfg_tokens",
                "mode_tokens",
                "proj_bias",
                "unembed_bias",
                "encoder",
                "self_cond_proj",
                "text_proj",
                "t_embedder",
                "self_cond_cfg_embedder",
                "blocks.0",
                "final_layer",
                "decode_proj",
                "unembedding",
            ],
            "cpu",
        ),
        "blocks.1": "disk",
    },
}

BLOCKS = {
    "transformer": "TransformerBlock",
    "llada": "LLaDABlock",
    "dream": "Qwen2DecoderLayer",
    "nemotron": "Ministral3DecoderLayer",
    "mdlm": "DDiTBlock",
    "bd3lm": "DDiTBlock",
    "flung": "FlungBlock",
    "sigma": "Ministral3DecoderLayer",
    "sedd": "DDiTBlock",
    "sedd_uniform": "DDiTBlock",
    "sedd_noeos": "DDiTBlock",
    "udlm": "DDiTBlock",
    "duo": "DDiTBlock",
    "gaussian_velocity": "DDiTBlock",
    "embedding_flow": "DDiTBlock",
    "gaussian": "TransformerBlock",
    "elf": "ELFBlock",
}


def saved(kind: str, path: Path) -> tuple[PreTrainedModel, DiffusionMethod]:
    """The model, saved at ``path``, and its method."""
    model, method = model_of(kind)
    model.save_pretrained(path)
    return model, method


HELD_BY_THE_MODEL: dict[type[PreTrainedModel], list[str]] = {
    BD3LM: list(SCALARS),
    ELF: [
        "t_emb_tokens",
        "self_cond_cfg_tokens",
        "mode_tokens",
        "proj_bias",
        "unembed_bias",
    ],
}
"""The tensors that a model itself holds, not one of its modules."""


def read_with_map(
    cls: type[PreTrainedModel], path: Path, placed: dict[str, str], offload: Path
) -> PreTrainedModel:
    """The saved model read with a map of several places. The one warning is
    of the names in :data:`HELD_BY_THE_MODEL`, which are no modules."""
    options: dict[str, Any] = {"device_map": placed, "offload_folder": str(offload)}
    held = HELD_BY_THE_MODEL.get(cls)
    if held is None:
        return cls.from_pretrained(path, **options)
    with pytest.warns(UserWarning, match="do not match any submodules") as caught:
        model = cls.from_pretrained(path, **options)
    (warning,) = caught
    assert all(name in str(warning.message) for name in held)
    return model


def weights(model: nn.Module) -> dict[str, Tensor]:
    """The model's weights, those offloaded to the disk read back.
    Accelerate gives the modules' tensors and leaves out those that the model
    itself holds, which are never offloaded here."""
    own = {n: v for n, v in model.state_dict().items() if "." not in n}
    assert not any(value.is_meta for value in own.values())
    return own | get_state_dict_offloaded_model(model)


def assert_alike(mapped: nn.Module, whole: nn.Module, source: nn.Module) -> None:
    """The conditions of the comparisons: the weights of the saved model,
    float32, eval mode."""
    expected = whole.state_dict()
    actual = weights(mapped)
    theirs = source.state_dict()
    assert sorted(actual) == sorted(expected) == sorted(theirs)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype == torch.float32, name
        assert_same(actual[name].cpu(), value, name)
        assert_same(theirs[name], value, name)
    for model in (mapped, whole):
        assert not any(module.training for module in model.modules())


def assert_same_predictions(
    kind: str, method: DiffusionMethod, mapped: nn.Module, whole: nn.Module
) -> None:
    """Every field of the mapped model's bound prediction equals that of the
    model read whole, each call given its own copy of the state."""
    bound, reference = method.bind(mapped), copy.deepcopy(method).bind(whole)
    assert bound.network is mapped and bound.device == torch.device("cpu")
    states = families.FAMILIES[kind].states
    for (name, state), again in zip(states().items(), states().values(), strict=True):
        with torch.no_grad():
            actual, expected = bound.predict(state), reference.predict(again)
        for field in FIELDS:
            assert_same(
                getattr(actual, field), getattr(expected, field), f"{name}: {field}"
            )


@pytest.mark.parametrize("kind", KINDS)
def test_device_map_cpu_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    source, method = saved(kind, tmp_path / "model")
    whole = CLASSES[kind].from_pretrained(tmp_path / "model")
    mapped = CLASSES[kind].from_pretrained(tmp_path / "model", device_map="cpu")
    assert {p.device.type for p in mapped.parameters()} == {"cpu"}
    assert_alike(mapped, whole, source)
    assert_same_predictions(kind, method, mapped, whole)


@pytest.mark.parametrize("kind", KINDS)
def test_a_block_offloaded_to_the_disk_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    source, method = saved(kind, tmp_path / "model")
    whole = CLASSES[kind].from_pretrained(tmp_path / "model")
    assert BLOCKS[kind] in (whole._no_split_modules or ())
    offloaded = read_with_map(
        CLASSES[kind], tmp_path / "model", DISK_MAPS[kind], tmp_path / "offload"
    )
    # transformers sets the attribute when it loads with a device map.
    placed = cast(dict[str, str], offloaded.hf_device_map)
    assert placed == DISK_MAPS[kind]
    disk = [name for name, place in placed.items() if place == "disk"]
    assert [type(offloaded.get_submodule(name)).__name__ for name in disk] == [
        BLOCKS[kind]
    ]
    # The offloaded block's parameters are placeholders until a call loads them.
    assert {p.device.type for p in offloaded.get_submodule(disk[0]).parameters()} == {
        "meta"
    }
    assert_alike(offloaded, whole, source)
    assert_same_predictions(kind, method, offloaded, whole)


# --- the first parameter offloaded --------------------------------------------------

SAMPLERS: dict[str, Callable[[], Sampler]] = {
    "transformer": lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
    "llada": lambda: LLaDASampler(num_steps=4, block_length=4),
    "dream": lambda: DreamSampler(num_steps=4),
    "nemotron": lambda: NemotronDiffusionSampler(4, use_cache=True),
    "mdlm": lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
    "bd3lm": lambda: BlockDiffusionSampler(inputs.BLOCK, use_cache=True),
    # It reads the table, which is offloaded too, through the module.
    "flung": lambda: FLUNGBlockSampler(
        3,
        stable_stop=0,
        max_new_tokens=8,
        eos_token_id=inputs.ABSENT,
        pad_token_id=inputs.PAD,
    ),
    **{
        kind: families.FAMILIES[kind].sampler
        for kind in (
            "sedd",
            "sedd_uniform",
            "sedd_noeos",
            "udlm",
            "duo",
            "gaussian",
            "gaussian_velocity",
            "embedding_flow",
            "elf",
        )
    },
}


def assert_same_losses(actual: Any, expected: Any) -> None:
    """The loss of a bound model on a batch, each given its own
    copy and a generator of its own."""

    def loss_of(model: Any) -> Callable[[Any], Tensor]:
        def loss(batch: Any) -> Tensor:
            generator = torch.Generator().manual_seed(3)
            return model(**batch, generator=generator).loss

        return loss

    with torch.no_grad():
        mine, theirs = on_copies(
            inputs.whole_batches()[0], loss_of(actual), loss_of(expected)
        )
    assert_same(mine, theirs, "loss")


def first_on_disk(model: PreTrainedModel, path: Path) -> PreTrainedModel:
    """``model`` saved and read with the module of its first parameter (the
    token embedding; in an ``EmbeddingDiffusionModel``, a layer of the time's
    network; in ELF, a tensor of its own) on the disk and every other module on
    the CPU."""
    names = [name for name, _ in model.named_parameters()]
    # ELF's first parameters are its own, not a module's.
    first = names[0].rpartition(".")[0] or names[0]
    placed: dict[str, str] = {}

    def place(module: nn.Module, prefix: str) -> None:
        for name, child in module.named_children():
            if first.startswith(f"{prefix}{name}."):
                place(child, f"{prefix}{name}.")
            else:
                placed[prefix + name] = "disk" if prefix + name == first else "cpu"

    place(model, "")
    # What the model itself holds (BD3-LM's range).
    held = [name for name in model.state_dict() if "." not in name]
    placed |= {name: "disk" if name == first else "cpu" for name in held}
    assert placed[first] == "disk"
    model.save_pretrained(path / "model")
    return read_with_map(type(model), path / "model", placed, path / "offload")


def in_cpu_memory(model: PreTrainedModel, path: Path) -> PreTrainedModel:
    """Every weight kept in the CPU's memory and loaded for each call, with
    the CPU as the device the calls run on. It simulates the hooks Accelerate
    puts on the modules a map leaves on the CPU when others are on a GPU; no
    GPU is used."""
    del path
    model = copy.deepcopy(model)
    cpu_offload(model, execution_device=torch.device("cpu"))
    return model


def in_chains(model: PreTrainedModel, path: Path) -> PreTrainedModel:
    """``in_cpu_memory`` with a hook that does nothing chained after each of
    Accelerate's, twice: Accelerate nests the chains."""
    model = in_cpu_memory(model, path)
    for module in model.modules():
        if hasattr(module, "_hf_hook"):
            for _ in range(2):
                add_hook_to_module(module, ModelHook(), append=True)
            assert isinstance(module._hf_hook, SequentialHook)
    return model


def sample(kind: str, model: Any) -> tuple[Tensor, int | None, Tensor]:
    generator = torch.Generator().manual_seed(5)
    given: dict[str, Any] = {"prompt_ids": torch.tensor([[3, 1, 4, 2]])}
    if not families.FAMILIES[kind].takes_a_prompt:
        given = {"batch_size": 1}
    out = SAMPLERS[kind]().sample_bound(
        model,
        **given,
        seq_len=12,
        generator=generator,
    )
    return out.tokens, out.nfe, generator.get_state()


@pytest.mark.parametrize("place", [first_on_disk, in_cpu_memory, in_chains])
@pytest.mark.parametrize("kind", sorted(SAMPLERS))
def test_a_sampler_without_a_device_runs_with_the_first_parameter_offloaded(
    kind: str,
    place: Callable[[PreTrainedModel, Path], PreTrainedModel],
    tmp_path: Path,
) -> None:
    whole, method = model_of(kind)
    if (kind, place) == ("elf", first_on_disk):
        # The first parameter is the model's own, and a map cannot put a
        # tensor that is in no module on the disk.
        with pytest.raises(ValueError, match="t_emb_tokens is on the meta device"):
            place(whole, tmp_path)
        return
    offloaded = place(whole, tmp_path)
    # What transformers gives as the device: the first parameter's placeholder.
    assert offloaded.device.type == "meta"
    model = method.bind(offloaded)
    reference = copy.deepcopy(method).bind(whole)
    assert model.device == torch.device("cpu")
    tokens, nfe, state = sample(kind, model)
    expected, expected_nfe, expected_state = sample(kind, reference)
    assert_same(tokens, expected, "tokens")
    assert nfe == expected_nfe
    assert_same(state, expected_state, "generator state")
    assert offloaded.device.type == "meta"


@pytest.mark.parametrize("kind", ["gaussian", "gaussian_velocity", "embedding_flow"])
def test_a_table_on_the_disk_decodes_and_scores_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    """The table of an ``EmbeddingDiffusionModel`` is called by the sampler
    and the objective, not by the model's ``forward``."""
    source, method = saved(kind, tmp_path / "model")
    placed = DISK_MAPS[kind] | {
        "network.backbone.blocks.1": "cpu",
        "representation": "disk",
    }
    offloaded = read_with_map(
        CLASSES[kind], tmp_path / "model", placed, tmp_path / "offload"
    )
    table = offloaded.get_parameter("representation.embedding.weight")
    assert table.is_meta
    whole = CLASSES[kind].from_pretrained(tmp_path / "model")
    assert_alike(offloaded, whole, source)
    assert_same_predictions(kind, method, offloaded, whole)
    sides = [copy.deepcopy(method).bind(model) for model in (offloaded, whole)]
    (tokens, nfe, state), (expected, expected_nfe, expected_state) = (
        sample(kind, side) for side in sides
    )
    assert_same(tokens, expected, "tokens")
    assert nfe == expected_nfe
    assert_same(state, expected_state, "generator state")
    assert_same_losses(*sides)


@pytest.mark.parametrize("place", ["cpu", "block_on_disk"])
def test_elf_with_a_referenced_encoder_kept_in_memory(
    place: str, tmp_path: Path
) -> None:
    """The save holds none of the encoder's weights; reading with a map reads
    them from their source."""
    layout.save_encoder(tmp_path / "t5")
    whole = layout.model(layout.random_tensors(0), tmp_path / "t5")
    whole.save_pretrained(tmp_path / "model")
    if place == "cpu":
        model = ELF.from_pretrained(tmp_path / "model", device_map="cpu")
    else:
        model = cast(
            ELF,
            read_with_map(
                ELF, tmp_path / "model", DISK_MAPS["elf"], tmp_path / "offload"
            ),
        )
        assert model.get_parameter("blocks.1.attn.qkv.weight").is_meta
    assert model.encoder_loaded
    layout.assert_same_predictions(model, whole)
    assert_same_losses(elf_method().bind(model), elf_method().bind(whole))


@pytest.mark.parametrize("place", ["everything", "encoder", "one_block"])
def test_elf_refuses_to_read_a_referenced_encoder_onto_the_disk(
    place: str, tmp_path: Path
) -> None:
    layout.save_encoder(tmp_path / "t5")
    whole = layout.model(layout.random_tensors(0), tmp_path / "t5")
    whole.save_pretrained(tmp_path / "model")
    in_memory = dict.fromkeys(DISK_MAPS["elf"], "cpu")
    with pytest.raises(IncompatibleComponentsError, match=r"encoder.*meta device"):
        if place == "everything":
            ELF.from_pretrained(
                tmp_path / "model",
                device_map={"": "disk"},
                offload_folder=str(tmp_path / "offload"),
            )
        elif place == "encoder":
            placed = in_memory | {"encoder": "disk"}
            read_with_map(ELF, tmp_path / "model", placed, tmp_path / "offload")
        else:
            del in_memory["encoder"]
            placed = in_memory | {
                "encoder.shared": "cpu",
                "encoder.encoder.embed_tokens": "cpu",
                "encoder.encoder.block": "disk",
                "encoder.encoder.final_layer_norm": "cpu",
            }
            read_with_map(ELF, tmp_path / "model", placed, tmp_path / "offload")


def test_elf_refuses_to_read_a_referenced_encoder_offloaded_to_the_cpu(
    tmp_path: Path,
) -> None:
    """As a map with the encoder on the CPU and other modules on a GPU leaves
    it, simulated on the CPU: the hooks hold the values from before the
    reading, and ``encode`` would run on those without an error."""
    layout.save_encoder(tmp_path / "t5")
    whole = layout.model(layout.random_tensors(0), tmp_path / "t5")
    model = ELF(whole.config)
    cpu_offload(model, execution_device=torch.device("cpu"))
    with pytest.raises(IncompatibleComponentsError, match=r"encoder.*meta device"):
        model.load_referenced_weights()
    assert not model.encoder_loaded


def test_elf_encodes_with_a_referenced_encoder_offloaded_after_the_reading(
    tmp_path: Path,
) -> None:
    layout.save_encoder(tmp_path / "t5")
    whole = layout.model(layout.random_tensors(0), tmp_path / "t5")
    whole.save_pretrained(tmp_path / "model")
    model = ELF.from_pretrained(tmp_path / "model")
    disk_offload(
        model.encoder,
        str(tmp_path / "offload"),
        execution_device=torch.device("cpu"),
    )
    assert all(weight.is_meta for weight in model.encoder.parameters())
    ids = torch.arange(6)[None]
    assert_same(model.encode(ids), whole.encode(ids), "encoder states")
