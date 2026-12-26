"""A plain model read with ``device_map`` and bound to its method predicts
as the same checkpoint read without one: DLMKit's Transformer with
``mdlm_method``, and the publisher-named LLaDA, Dream,
Nemotron-Labs-Diffusion, MDLM, BD3-LM, FLUNG 8B and Nemotron-Labs-Sigma with
their methods; and SEDD (in both layouts), UDLM, Duo, the plain
``EmbeddingDiffusionModel`` (Gaussian and ``flung_config``'s) and ELF (its
encoder in memory) with theirs, from ``tests/support/score_and_embedding_families.py``.

Two references, both in the same process, on the CPU, in float32 and eval
mode: the same saved model read without ``device_map``, and the composed
model holding the same weights (the pair of the plain-versus-composed
prediction tests in ``tests/plain``); every field of
``method.bind(model).predict(state)`` is compared bit for bit with both, each
call given its own copy of the state. Two maps are read for each model:
``device_map="cpu"``, and an explicit map that puts one block (the unit of
the model's ``_no_split_modules``) on the disk, with an offload folder. The
tests check that the weights (the offloaded ones read back through
Accelerate) are the same as the model's read whole and as the composed
model's under its names, the dtype and the mode.

The last tests offload the first parameter, whose device transformers gives
as the model's, and sample without naming a device, from the bound models and
from the composed ones. Nemotron-Labs-Sigma is not among them: it refuses to
read some of its weights offloaded, and ``test_plain_sigma_offload.py`` tests
which and its sampler.

Only the CPU and the disk are exercised: this machine's tests see no GPU, so
a map over GPUs, a method on another device than the model's first
parameter and ``device_map="auto"`` across accelerators are not.
"""

import copy
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import cpu_offload
from accelerate.hooks import ModelHook, SequentialHook, add_hook_to_module
from accelerate.utils.modeling import get_state_dict_offloaded_model
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import (
    dream_method,
    elf_method,
    llada_method,
    mdlm_method,
    nemotron_diffusion_method,
)
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM, SEDD
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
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
from dlmkit.types import DiffusionState
from tests.plain import elf_layout as layout
from tests.plain import test_dream_method as dream
from tests.plain import test_elf_method as elf
from tests.plain import test_flung_method as flung
from tests.plain import test_llada_method as llada
from tests.plain import test_mdlm_method as published_mdlm
from tests.plain import test_nemotron_method as nemotron
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases
from tests.support import published_families as families
from tests.support import score_and_embedding_families as scored
from tests.support.copies import on_copies

pytestmark = pytest.mark.filterwarnings("error")


def transformer() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed MDLM of the plain-versus-composed prediction tests and
    the plain Transformer with its weights."""
    composed, bound = mdlm.pair()
    model = bound.network
    assert isinstance(model, TransformerModel)
    return composed, model, mdlm_method(mask_token_id=cases.MASK)


def plain_llada() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed LLaDA of the plain-versus-composed prediction tests and
    the publisher-named LLaDA with its weights."""
    composed, bound = llada.pair()
    model = bound.network
    assert isinstance(model, LLaDAModelLM)
    return composed, model, llada_method(mask_token_id=cases.MASK)


def plain_dream() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed Dream of the plain-versus-composed prediction tests and
    the publisher-named Dream with its weights."""
    composed, bound = dream.pair()
    return composed, dream.plain_of(bound), dream_method(mask_token_id=cases.MASK)


def plain_nemotron() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed Nemotron-Labs-Diffusion of the plain-versus-composed
    prediction tests and the publisher-named one with its weights."""
    composed, bound = nemotron.pair()
    method = nemotron_diffusion_method(mask_token_id=cases.MASK)
    return composed, nemotron.plain_of(bound), method


def published(
    pair: Callable[[], families.Pair],
) -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed model of a pair, the publisher-named one with its weights
    and the method."""
    composed, bound = pair()
    model = bound.network
    assert isinstance(model, PreTrainedModel)
    return composed, model, bound.method


MODELS: dict[
    str, Callable[[], tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]]
] = {
    "transformer": transformer,
    "llada": plain_llada,
    "dream": plain_dream,
    "nemotron": plain_nemotron,
    "mdlm": lambda: published(published_mdlm.pair),
    "bd3lm": lambda: published(families.bd3lm_pair),
    "flung": lambda: published(families.flung_pair),
    "sigma": lambda: published(families.sigma_pair),
    **{kind: partial(published, f.pair) for kind, f in scored.FAMILIES.items()},
}

COMPOSED_NAMES: dict[str, Callable[[str], str]] = {
    "transformer": lambda name: f"network.{name}",
    "llada": lambda name: f"network.{llada.port_name(name)}",
    "dream": lambda name: f"network.{name}",
    "nemotron": lambda name: f"network.{nemotron.port_name(name)}",
    "mdlm": lambda name: f"network.{families.ddit_network_name(name)}",
    "bd3lm": lambda name: f"network.{families.ddit_network_name(name)}",
    "flung": flung.composed_name,
    "sigma": lambda name: f"network.{families.sigma_network_name(name)}",
    **{kind: f.composed_name for kind, f in scored.FAMILIES.items()},
}
"""The composed model's name of a plain model's tensor."""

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

STATES: dict[str, Callable[[], dict[str, DiffusionState]]] = {
    "transformer": mdlm.states,
    "llada": llada.states,
    "dream": dream.shifted_states,
    "nemotron": nemotron.states,
    "mdlm": llada.states,
    "bd3lm": llada.states,
    "flung": families.flung_states,
    "sigma": families.sigma_states,
    **{kind: f.states for kind, f in scored.FAMILIES.items()},
}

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
    **dict.fromkeys(scored.FAMILIES, "DDiTBlock"),
    "gaussian": "TransformerBlock",
    "elf": "ELFBlock",
}


def saved(kind: str, path: Path) -> tuple[DiffusionLanguageModel, DiffusionMethod]:
    """Save the plain model; the composed model with the same weights, in
    eval mode, and the method."""
    composed, model, method = MODELS[kind]()
    model.save_pretrained(path)
    return composed.eval(), method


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


def assert_alike(
    kind: str, mapped: nn.Module, whole: nn.Module, composed: DiffusionLanguageModel
) -> None:
    """The conditions of the comparisons: the same weights (the composed
    model's under its names), float32, eval mode. The states are built
    afresh for each call."""
    expected = whole.state_dict()
    actual = weights(mapped)
    theirs = composed.state_dict()
    rename = COMPOSED_NAMES[kind]
    assert sorted(actual) == sorted(expected)
    # The DDiT family also stores tensors that the composed model does not hold.
    shared = families.ddit_shared(expected)
    assert sorted(rename(name) for name in shared) == sorted(theirs)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype == torch.float32, name
        mdlm.assert_same(actual[name].cpu(), value, name)
        if name in shared:
            mdlm.assert_same(theirs[rename(name)], value, name)
    for model in (mapped, whole, composed):
        assert not any(module.training for module in model.modules())


def assert_same_predictions(
    kind: str,
    method: DiffusionMethod,
    mapped: nn.Module,
    whole: nn.Module,
    composed: DiffusionLanguageModel,
) -> None:
    """Every field of the mapped model's bound prediction equals that of
    the model read whole and that of the composed model, each call given
    its own copy of the state."""
    bound, reference = method.bind(mapped), copy.deepcopy(method).bind(whole)
    assert bound.network is mapped and bound.device == torch.device("cpu")
    copies = zip(
        STATES[kind]().items(),
        STATES[kind]().values(),
        STATES[kind]().values(),
        strict=True,
    )
    for (name, state), again, once_more in copies:
        with torch.no_grad():
            actual = bound.predict(state)
            expected = reference.predict(again)
            direct = composed.predict(once_more)
        for field in mdlm.FIELDS:
            for other, what in ((expected, "whole"), (direct, "composed")):
                mdlm.assert_same(
                    getattr(actual, field),
                    getattr(other, field),
                    f"{name}: {field} ({what})",
                )


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_device_map_cpu_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    composed, method = saved(kind, tmp_path / "model")
    whole = CLASSES[kind].from_pretrained(tmp_path / "model")
    mapped = CLASSES[kind].from_pretrained(tmp_path / "model", device_map="cpu")
    assert {p.device.type for p in mapped.parameters()} == {"cpu"}
    assert_alike(kind, mapped, whole, composed)
    assert_same_predictions(kind, method, mapped, whole, composed)


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_a_block_offloaded_to_the_disk_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    composed, method = saved(kind, tmp_path / "model")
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
    assert_alike(kind, offloaded, whole, composed)
    assert_same_predictions(kind, method, offloaded, whole, composed)


# --- the first parameter offloaded --------------------------------------------------

SAMPLERS: dict[str, Callable[[], Sampler]] = {
    "transformer": lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
    "llada": lambda: LLaDASampler(num_steps=4, block_length=4),
    "dream": lambda: DreamSampler(num_steps=4),
    "nemotron": lambda: NemotronDiffusionSampler(4, use_cache=True),
    "mdlm": lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
    "bd3lm": lambda: BlockDiffusionSampler(cases.BLOCK, use_cache=True),
    # It reads the table, which is offloaded too, through the module.
    "flung": lambda: FLUNGBlockSampler(
        3,
        stable_stop=0,
        max_new_tokens=8,
        eos_token_id=cases.ABSENT,
        pad_token_id=cases.PAD,
    ),
    **{kind: f.sampler for kind, f in scored.FAMILIES.items()},
}


def assert_same_losses(actual: Any, expected: Any) -> None:
    """The loss of a bound or composed model on a batch, each given its own
    copy and a generator of its own."""

    def loss_of(model: Any) -> Callable[[Any], Tensor]:
        def loss(batch: Any) -> Tensor:
            generator = torch.Generator().manual_seed(3)
            return model(**batch, generator=generator).loss

        return loss

    with torch.no_grad():
        mine, theirs = on_copies(
            cases.whole_batches()[0], loss_of(actual), loss_of(expected)
        )
    mdlm.assert_same(mine, theirs, "loss")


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
    if kind in scored.FAMILIES and not scored.FAMILIES[kind].takes_a_prompt:
        given = {"batch_size": 1}
    out = SAMPLERS[kind]().sample(
        model,
        **given,
        seq_len=12,
        generator=generator,
    )
    return out.tokens, out.nfe, generator.get_state()


@pytest.mark.parametrize("place", [first_on_disk, in_cpu_memory, in_chains])
@pytest.mark.parametrize("form", ["bound", "composed"])
@pytest.mark.parametrize("kind", sorted(SAMPLERS))
def test_a_sampler_without_a_device_runs_with_the_first_parameter_offloaded(
    kind: str,
    form: str,
    place: Callable[[PreTrainedModel, Path], PreTrainedModel],
    tmp_path: Path,
) -> None:
    if (kind, form, place) == ("elf", "bound", first_on_disk):
        # The first parameter is the model's own, and a map cannot put a
        # tensor that is in no module on the disk.
        composed, plain, _ = MODELS[kind]()
        with pytest.raises(ValueError, match="t_emb_tokens is on the meta device"):
            place(plain.eval(), tmp_path)
        return
    composed, plain, method = MODELS[kind]()
    whole = (plain if form == "bound" else composed).eval()
    offloaded = place(whole, tmp_path)
    # What transformers gives as the device: the first parameter's placeholder.
    assert offloaded.device.type == "meta"
    model, reference = offloaded, whole
    if form == "bound":
        model = method.bind(offloaded)
        reference = copy.deepcopy(method).bind(whole)
        assert model.device == torch.device("cpu")
    tokens, nfe, state = sample(kind, model)
    expected, expected_nfe, expected_state = sample(kind, reference)
    mdlm.assert_same(tokens, expected, "tokens")
    assert nfe == expected_nfe
    mdlm.assert_same(state, expected_state, "generator state")
    assert offloaded.device.type == "meta"


@pytest.mark.parametrize("kind", ["gaussian", "gaussian_velocity", "embedding_flow"])
def test_a_table_on_the_disk_decodes_and_scores_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    """The table of an ``EmbeddingDiffusionModel`` is called by the sampler
    and the objective, not by the model's ``forward``."""
    composed, method = saved(kind, tmp_path / "model")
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
    assert_alike(kind, offloaded, whole, composed)
    assert_same_predictions(kind, method, offloaded, whole, composed)
    sides = [copy.deepcopy(method).bind(model) for model in (offloaded, whole)]
    (tokens, nfe, state), (expected, expected_nfe, expected_state) = (
        sample(kind, side) for side in sides
    )
    mdlm.assert_same(tokens, expected, "tokens")
    assert nfe == expected_nfe
    mdlm.assert_same(state, expected_state, "generator state")
    assert_same_losses(*sides)


@pytest.mark.parametrize("place", ["cpu", "block_on_disk"])
def test_elf_with_a_referenced_encoder_kept_in_memory(
    place: str, tmp_path: Path
) -> None:
    """The save holds none of the encoder's weights; reading with a map reads
    them from their source. A map that puts such an encoder on the disk is a
    known limitation, not run here."""
    layout.save_encoder(tmp_path / "t5")
    composed = layout.composed(layout.random_tensors(0), tmp_path / "t5")
    elf.plain_of(composed).save_pretrained(tmp_path / "model")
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
    layout.assert_same_predictions(model, composed)
    assert_same_losses(elf_method().bind(model), composed)
