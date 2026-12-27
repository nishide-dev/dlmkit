"""``from_pretrained(device_map="auto")`` with parts offloaded to the CPU and
to the disk gives the same outputs as the model loaded whole."""

import copy
import dataclasses
from collections.abc import Collection
from pathlib import Path
from typing import Any, TypeVar

import pytest
import torch
from accelerate import cpu_offload
from torch import nn
from transformers import DynamicCache
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit.evaluation import GPT2_LARGE, Scorer, score_texts
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.integrations.diffusers import PipelineModel
from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    elf_config,
    mdlm_config,
    nemotron_sigma_config,
)
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register
from dlmkit.samplers import ELFSampler, MaskedAncestralSampler, Sampler
from dlmkit.schedules import LinearTimeGrid, TimeSampler
from tests.evaluation.test_scorer import EOS_ID, build_model, build_tokenizer
from tests.samplers import test_nemotron_sigma_sampler as sigma

M = TypeVar("M", bound=nn.Module)

TINY_T5 = T5Config(
    vocab_size=64, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_heads=4,
    dropout_rate=0.0,
)  # fmt: skip


def _config(name: str) -> DiffusionLanguageModelConfig:
    if name == "mdlm":
        return mdlm_config(
            vocab_size=64, hidden_size=64, num_layers=4, num_heads=4, cond_dim=16,
            dropout=0.0,
        )  # fmt: skip
    return elf_config(
        encoder=TINY_T5, allow_random_encoder=True, vocab_size=60,
        max_position_embeddings=16, bottleneck_dim=4, hidden_size=64,
        num_layers=4, num_heads=4,
    )  # fmt: skip


def _saved(path: Path, name: str = "mdlm") -> Path:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(_config(name))
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(path)
    return path


def _outputs(model: DiffusionLanguageModel) -> tuple[torch.Tensor, ...]:
    ids = torch.randint(0, 60, (2, 12), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        loss = model(input_ids=ids, generator=torch.Generator().manual_seed(3)).loss
        assert loss is not None
        if model.representation is not None:
            return (loss,)
        log_probs = model(input_ids=ids, timestep=torch.tensor([0.3, 0.8])).log_probs
    assert log_probs is not None
    return loss, log_probs


def test_offloading_to_the_cpu_and_the_disk_keeps_the_outputs(tmp_path: Path) -> None:
    path = _saved(tmp_path / "model")
    whole = DiffusionLanguageModel.from_pretrained(path)
    offloaded = DiffusionLanguageModel.from_pretrained(
        path,
        device_map="auto",
        max_memory={"cpu": 600_000},
        offload_folder=str(tmp_path / "offload"),
    )
    placements = set(offloaded.hf_device_map.values())
    assert "disk" in placements and placements - {"disk"}
    for actual, expected in zip(_outputs(offloaded), _outputs(whole), strict=True):
        assert torch.equal(actual, expected)


def test_an_elf_network_offloaded_to_the_disk_keeps_the_loss(tmp_path: Path) -> None:
    # An explicit map: "auto" would split ELF's backbone, whose time, guidance
    # and mode tokens are parameters of the backbone itself, and accelerate
    # warns that such keys are not submodules (the outputs are the same).
    path = _saved(tmp_path / "model", "elf")
    whole = DiffusionLanguageModel.from_pretrained(path)
    device_map = {
        "network": "disk",
        "representation": "cpu",
        "process": "cpu",
        "parameterization": "cpu",
        "objective": "cpu",
    }
    offloaded = DiffusionLanguageModel.from_pretrained(
        path, device_map=device_map, offload_folder=str(tmp_path / "offload")
    )
    assert offloaded.hf_device_map == device_map
    for actual, expected in zip(_outputs(offloaded), _outputs(whole), strict=True):
        assert torch.equal(actual, expected)


def test_device_map_auto_on_the_cpu_alone_keeps_the_outputs(tmp_path: Path) -> None:
    path = _saved(tmp_path / "model")
    whole = DiffusionLanguageModel.from_pretrained(path)
    mapped = DiffusionLanguageModel.from_pretrained(path, device_map="cpu")
    assert {p.device.type for p in mapped.parameters()} == {"cpu"}
    for actual, expected in zip(_outputs(mapped), _outputs(whole), strict=True):
        assert torch.equal(actual, expected)


@register("test_offload_mdlm_with_buffer")
class _ObjectiveWithBuffer(MDLMObjective):
    """A user's objective that holds a tensor (a buffer)."""

    # Annotated with the kind, so that the saved time sampler "uniform" (also
    # the name of a process) is read as a time sampler.
    def __init__(self, time_sampler: TimeSampler | None = None) -> None:
        super().__init__(time_sampler)
        self.register_buffer("scale", torch.ones(()))


def test_only_the_hooks_of_components_without_tensors_are_removed(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(_config("mdlm"))
    model.swap(objective=_ObjectiveWithBuffer())
    model.save_pretrained(tmp_path / "model")
    offloaded = DiffusionLanguageModel.from_pretrained(
        tmp_path / "model",
        device_map="auto",
        max_memory={"cpu": 600_000},
        offload_folder=str(tmp_path / "offload"),
    )
    assert not hasattr(offloaded.process, "_hf_hook")
    assert not hasattr(offloaded.parameterization, "_hf_hook")
    # A component that holds tensors keeps the hook that places them.
    assert hasattr(offloaded.objective, "_hf_hook")


# --- the first parameter offloaded --------------------------------------------------


def _in_cpu_memory(model: M) -> M:
    """Every weight kept in the CPU's memory and loaded for each call: the
    first parameter, whose device transformers gives as the model's, is a
    placeholder on the meta device."""
    model = copy.deepcopy(model)
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert next(model.parameters()).device.type == "meta"
    return model


@pytest.mark.parametrize("name", ["mdlm", "elf"])
def test_a_sampler_without_a_device_gives_the_samples_of_the_model_in_memory(
    name: str, tmp_path: Path
) -> None:
    whole = DiffusionLanguageModel.from_pretrained(_saved(tmp_path, name))
    sampler: Sampler = (
        MaskedAncestralSampler(LinearTimeGrid(4))
        if name == "mdlm"
        else ELFSampler(4, gamma=1.5, guidance_scale=3.0)
    )
    tokens = [
        sampler.sample(
            model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(4)
        ).tokens
        for model in (_in_cpu_memory(whole), whole)
    ]
    assert torch.equal(*tokens)


def test_the_scorer_and_the_pipeline_model_take_inputs_on_the_execution_device(
    tmp_path: Path,
) -> None:
    whole = DiffusionLanguageModel.from_pretrained(_saved(tmp_path / "model"))
    pipeline = PipelineModel(_in_cpu_memory(whole))
    assert pipeline.device == torch.device("cpu")
    ids = torch.randint(0, 60, (2, 8), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        actual, expected = pipeline(ids).logits, PipelineModel(whole)(ids).logits
    assert actual is not None and expected is not None
    assert torch.equal(actual, expected)

    tokenizer = build_tokenizer()
    loaded = Scorer(GPT2_LARGE, build_model(), tokenizer, EOS_ID)
    offloaded = dataclasses.replace(loaded, model=_in_cpu_memory(loaded.model))
    texts = ["hello", "a"]
    assert torch.equal(
        score_texts(offloaded, texts, eos_targets="exclude", max_length=16).nll_sum,
        score_texts(loaded, texts, eos_targets="exclude", max_length=16).nll_sum,
    )


def _sigma_model() -> DiffusionLanguageModel:
    torch.manual_seed(0)
    config = nemotron_sigma_config(
        network=NemotronSigmaConfig(
            vocab_size=50,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        )
    )
    return DiffusionLanguageModel(config).eval()


def test_nemotron_sigmas_cached_call_makes_its_mask_where_the_state_is() -> None:
    """A cached call without a mask, with only the token embedding offloaded
    (the network reads other weights outside their modules' calls, where they
    cannot be offloaded)."""
    whole = _sigma_model().network
    network = copy.deepcopy(whole)
    assert isinstance(network, NemotronSigmaModel)
    cpu_offload(network.model.embed_tokens, execution_device=torch.device("cpu"))
    assert network.device.type == "meta"
    ids = torch.arange(1, 6)[None]
    states = torch.zeros(1, 5, network.embedding_dim)
    with torch.no_grad():
        actual, expected = (
            model(
                latents=states, timestep=torch.zeros(1, 5), clean_tokens=ids,
                cache=DynamicCache(config=whole.model.config),
            ).logits
            for model in (network, whole)
        )  # fmt: skip
    assert torch.equal(actual, expected)


# --- Nemotron-Labs-Sigma, which reads weights outside their modules' calls ---------

DIRECT = (
    "replaid_input_linear",
    "replaid_selfcond_linear",
    "replaid_gamma_linear",
    "replaid_embedding_matrix",
    "gamma_bounds",
)


def _sigma_tokens(
    model: DiffusionLanguageModel, bounds: tuple[float, float] | None, **options: Any
) -> torch.Tensor:
    sampler = sigma._small(sampling_gamma_bounds=bounds)
    return sigma._sample(sampler, model, **options).tokens


def _sigma_on_disk(
    path: Path, disk: Collection[str]
) -> tuple[DiffusionLanguageModel, DiffusionLanguageModel]:
    """The small model read with the modules ``disk`` of its network on the
    disk and every other module on the CPU, and the model in memory."""
    whole = _sigma_model()
    whole.save_pretrained(path / "model")
    placed = dict.fromkeys(("process", "parameterization", "objective"), "cpu")
    network = whole.network
    assert isinstance(network, NemotronSigmaModel)
    names = ["lm_head", *DIRECT]
    names += [f"model.{name}" for name, _ in network.model.named_children()]
    assert set(disk) <= set(names)
    placed |= {f"network.{n}": "disk" if n in disk else "cpu" for n in names}
    offloaded = DiffusionLanguageModel.from_pretrained(
        path / "model", device_map=placed, offload_folder=str(path / "offload")
    )
    assert offloaded.hf_device_map == placed
    return offloaded, whole


@pytest.mark.parametrize("device", [None, "cpu"], ids=["default", "explicit"])
@pytest.mark.parametrize("name", DIRECT)
def test_nemotron_sigma_refuses_an_offloaded_weight_that_it_reads_directly(
    name: str, device: str | None, tmp_path: Path
) -> None:
    """The token embedding, the first parameter, is offloaded too, so that
    the default device is the hooks'. torch multiplies by a placeholder on the
    CPU without an error: the tokens would be wrong."""
    offloaded, _ = _sigma_on_disk(tmp_path, ("model.embed_tokens", name))
    assert offloaded.device.type == "meta"
    # The learned ends are read only when no bounds are given.
    bounds = None if name == "gamma_bounds" else (-5.0, 5.0)
    with pytest.raises(IncompatibleComponentsError, match=f"{name}.*offloaded"):
        _sigma_tokens(offloaded, bounds, device=device)


def test_nemotron_sigma_samples_with_the_weights_of_its_called_modules_offloaded(
    tmp_path: Path,
) -> None:
    """And with the learned ends, which are not read when bounds are given."""
    offloaded, whole = _sigma_on_disk(
        tmp_path, ("model.embed_tokens", "model.layers", "lm_head", "gamma_bounds")
    )
    bounds = (-5.0, 5.0)
    assert torch.equal(_sigma_tokens(offloaded, bounds), _sigma_tokens(whole, bounds))


def _sigma_call(network: nn.Module, cache: DynamicCache | None = None) -> torch.Tensor:
    """The network on two clean positions and three noisy ones with an
    estimate."""
    assert isinstance(network, NemotronSigmaModel)
    generator = torch.Generator().manual_seed(3)
    states, estimate = torch.randn(2, 1, 5, network.embedding_dim, generator=generator)
    time = torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.5]])
    with torch.no_grad():
        logits = network(
            latents=states, timestep=time, clean_tokens=torch.arange(1, 6)[None],
            log_snr=torch.zeros(1, 5), self_condition=estimate, cache=cache,
        ).logits  # fmt: skip
    assert logits is not None
    return logits


@pytest.mark.parametrize("name", DIRECT[:-1])
def test_nemotron_sigmas_refusal_leaves_the_cache_unchanged(name: str) -> None:
    network = _sigma_model().network
    assert isinstance(network, NemotronSigmaModel)
    cpu_offload(network.get_submodule(name), execution_device=torch.device("cpu"))
    cache = DynamicCache(config=network.model.config)
    with pytest.raises(IncompatibleComponentsError, match=f"{name}.*offloaded"):
        _sigma_call(network, cache)
    assert cache.get_seq_length() == 0


def test_nemotron_sigma_takes_weights_that_a_hook_loads_for_the_whole_call() -> None:
    """Accelerate's ``preload_module_classes`` loads every weight before the
    network's call: a placeholder outside the call is there when it is read."""
    whole = _sigma_model().network
    network = copy.deepcopy(whole)
    cpu_offload(
        network,
        execution_device=torch.device("cpu"),
        preload_module_classes=["NemotronSigmaModel"],
    )
    assert {p.device.type for p in network.parameters()} == {"meta"}
    assert torch.equal(_sigma_call(network), _sigma_call(whole))
