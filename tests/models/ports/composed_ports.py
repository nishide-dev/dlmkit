"""The builders of the composed model's ports that tests outside this directory
still import (``tests/plain/``): the configurations and networks that the classes
with the publishers' names replaced, and checkpoints in the published layouts
with the port that holds the same weights. They go with the composed model."""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig as UpstreamGemmaConfig,
)
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion
from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaTextConfig,
)

from dlmkit.models import (
    DiffusionGemmaConfig,
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DreamConfig,
    DreamModel,
    FLUNGConfig,
    FLUNGModel,
    LLaDAConfig,
    LLaDAModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    nemotron_sigma_config,
)
from dlmkit.models import llada_config as llada_preset
from dlmkit.models.diffusion_gemma.published import (
    diffusion_gemma_config_from_published,
)
from dlmkit.models.dream.published import dream_config_from_published
from dlmkit.models.llada.published import (
    LLADA_KEY_MAPPING,
    llada_config_from_published,
)
from dlmkit.models.nemotron_diffusion.published import (
    NEMOTRON_DIFFUSION_KEY_MAPPING,
    nemotron_diffusion_config_from_published,
)
from dlmkit.models.nemotron_sigma.published import nemotron_sigma_config_from_published
from dlmkit.objectives import D3PMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule
from tests.models.ports import flung_cases, sigma_cases
from tests.support.published_layouts import (
    tiny_dream_published,
    tiny_llada_published,
    tiny_nemotron_published,
)
from tests.support.small_diffusion_gemma import TEXT, VISION, C, V, perturb


def llada_config(**options: Any) -> LLaDAConfig:
    config = llada_config_from_published(tiny_llada_published())
    for key, value in options.items():
        setattr(config, key, value)
    return config


def llada_cache_model(
    *, layers: int = 2, dtype: torch.dtype = torch.float32, seed: int = 0, **options
) -> DiffusionLanguageModel:
    """The composed model of the sizes, options and random weights of
    ``tests/models/test_prefix_cache_llada.py``."""
    from tests.models.test_prefix_cache_llada import SIZES, _randomize

    arguments: dict[str, Any] = {**SIZES, "num_hidden_layers": layers, **options}
    arguments["intermediate_size"] = arguments.pop("mlp_hidden_size")
    config = llada_preset(network=LLaDAConfig(**arguments))
    model = DiffusionLanguageModel(config)
    _randomize(model.network, seed)
    return model.to(dtype).eval()


def dream_config(**options: Any) -> DreamConfig:
    config = dream_config_from_published(tiny_dream_published())
    for key, value in options.items():
        setattr(config, key, value)
    return config


def rename(name: str, mapping: dict[str, str]) -> str:
    for pattern, target in mapping.items():
        name = re.sub(pattern, target, name)
    return name


def write_published(
    directory: Path, name: str, seed: int = 1
) -> tuple[dict[str, Tensor], Any]:
    """A checkpoint in the published layout (config.json and safetensors) with
    random tensors, and the port that holds the same weights."""
    # Imported here: that module gives this one's names to other tests.
    from tests.models.ports.test_ports import _llada_published_names

    reference: LLaDAModel | DreamModel
    if name == "llada":
        config = tiny_llada_published()
        published = _llada_published_names(config["n_layers"])
        torch.manual_seed(seed)
        reference = LLaDAModel(llada_config_from_published(config)).eval()
    else:
        config = tiny_dream_published()
        published = None
        torch.manual_seed(seed)
        reference = DreamModel(dream_config_from_published(config)).eval()
    state = {key: value.clone() for key, value in reference.state_dict().items()}
    if published is not None:
        by_port_name = {rename(key, LLADA_KEY_MAPPING): key for key in published}
        state = {by_port_name[key]: value for key, value in state.items()}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(state, directory / "model.safetensors")
    return state, reference


def nemotron_config(**options: Any) -> NemotronDiffusionConfig:
    config = nemotron_diffusion_config_from_published(tiny_nemotron_published())
    for key, value in options.items():
        setattr(config, key, value)
    return config


def nemotron_network(seed: int = 0, **options: Any) -> NemotronDiffusionModel:
    torch.manual_seed(seed)
    return NemotronDiffusionModel(nemotron_config(**options)).eval()


def write_nemotron_published(
    directory: Path, seed: int = 1, **fields: Any
) -> tuple[dict[str, Tensor], NemotronDiffusionModel]:
    """A checkpoint in the published layout (config.json and safetensors) with
    random tensors, and the port that holds the same weights."""
    from tests.models.ports.test_nemotron_diffusion import _published_names

    config = tiny_nemotron_published(**fields)
    torch.manual_seed(seed)
    reference = NemotronDiffusionModel(
        nemotron_diffusion_config_from_published(config)
    ).eval()
    by_port_name = {
        rename(key, NEMOTRON_DIFFUSION_KEY_MAPPING): key
        for key in _published_names(config["num_hidden_layers"])
    }
    state = {
        by_port_name[key]: value.clone()
        for key, value in reference.state_dict().items()
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(state, directory / "model.safetensors")
    return state, reference


def _gemma_text(config: object) -> DiffusionGemmaTextConfig:
    assert isinstance(config, DiffusionGemmaConfig)
    text = config.text_config
    assert isinstance(text, DiffusionGemmaTextConfig)
    return text


def gemma_config(**text: Any) -> DiffusionGemmaConfig:
    return DiffusionGemmaConfig(text_config={**TEXT, **text}, canvas_length=C)


def gemma_network(
    dtype: torch.dtype = torch.float64, seed: int = 0, **text: Any
) -> DiffusionGemmaModel:
    torch.manual_seed(seed)
    network = DiffusionGemmaModel._from_config(
        gemma_config(**text), attn_implementation="sdpa", experts_implementation="eager"
    )
    perturb(network, seed)
    return network.to(dtype).eval()


def gemma_publisher(network: DiffusionGemmaModel) -> DiffusionGemmaForBlockDiffusion:
    """transformers' model with the network's weights (the vision tower keeps
    its own random ones)."""
    rope = _gemma_text(network.config).rope_parameters
    config = UpstreamGemmaConfig(
        text_config={**TEXT, "rope_parameters": rope},
        vision_config=dict(VISION),
        canvas_length=C,
    )
    torch.manual_seed(0)
    publisher = DiffusionGemmaForBlockDiffusion._from_config(
        config, attn_implementation="sdpa", experts_implementation="eager"
    )
    state: dict[str, Tensor] = {}
    for name, value in network.state_dict().items():
        if name.startswith("encoder."):
            state["model.encoder.language_model." + name[len("encoder.") :]] = value
        elif name.startswith("decoder."):
            state["model.decoder." + name[len("decoder.") :]] = value
        else:
            state[name] = value
    publisher = publisher.to(next(network.parameters()).dtype)
    missing, unexpected = publisher.load_state_dict(state, strict=False)
    assert not unexpected
    assert all(
        name.startswith(("model.encoder.vision_tower.", "model.encoder.embed_vision."))
        for name in missing
    )
    return publisher.eval()


def gemma_model(
    dtype: torch.dtype = torch.float64, **text: Any
) -> DiffusionLanguageModel:
    config = DiffusionLanguageModelConfig(
        network=gemma_config(**text),
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), V),
        parameterization=SoftmaxParameterization(),
        objective=D3PMObjective(),
    )
    torch.manual_seed(0)
    model = DiffusionLanguageModel(config)
    # transformers' default experts take no float64.
    model.network.set_experts_implementation("eager")
    perturb(model.network, 0)
    return model.to(dtype).eval()


def flung_reference_network(
    dtype: torch.dtype = torch.float32, setting: flung_cases.Setting = flung_cases.TINY
) -> FLUNGModel:
    """The network built directly with the weights of ``flung_cases.py``."""
    network = FLUNGModel(FLUNGConfig(**setting.sizes()))
    network.load_state_dict(flung_cases.weights(dtype, setting), strict=True)
    return network.to(dtype).eval()


def sigma_network_config(
    setting: sigma_cases.Setting = sigma_cases.BASE,
    *,
    layers: int | None = None,
    **options: Any,
) -> NemotronSigmaConfig:
    """The network configuration of ``setting`` (``layers`` replacing its
    number of layers)."""
    return NemotronSigmaConfig(
        vocab_size=setting.vocab,
        hidden_size=setting.hidden,
        intermediate_size=setting.intermediate,
        num_hidden_layers=setting.layers if layers is None else layers,
        num_attention_heads=setting.heads,
        num_key_value_heads=setting.kv_heads,
        head_dim=setting.head_dim,
        max_position_embeddings=setting.max_positions,
        **options,
    )


def sigma_rope_factor(config: NemotronSigmaConfig) -> float:
    """The YaRN factor of ``config``."""
    rope = config.rope_parameters
    assert isinstance(rope, dict)
    factor = rope["factor"]
    assert isinstance(factor, float)
    return factor


def sigma_reference_network(
    dtype: torch.dtype = torch.float32, setting: sigma_cases.Setting = sigma_cases.BASE
) -> NemotronSigmaModel:
    """The network built directly with the weights of ``sigma_cases.py``."""
    network = NemotronSigmaModel(sigma_network_config(setting))
    network.load_state_dict(sigma_cases.weights(dtype, setting), strict=True)
    return network.to(dtype).eval()


def sigma_generation_model(
    dtype: torch.dtype, case: sigma_cases.GenerationCase
) -> DiffusionLanguageModel:
    """The composed model of a run of ``sigma_cases.GENERATION_CASES``."""
    published = sigma_cases.generation_config(case)
    network = nemotron_sigma_config_from_published(published)
    model = DiffusionLanguageModel(nemotron_sigma_config(network=network))
    weights = sigma_cases.weights(torch.float32, case.setting)
    model.network.load_state_dict(weights, strict=True)
    return model.to(dtype).eval()


def sigma_view(model: DiffusionLanguageModel) -> Any:
    """What ``test_nemotron_sigma`` and ``test_nemotron_sigma_generation`` read
    of a bound model, with the backbone and the output layer of the composed one
    under the publisher's names."""
    network = model.network
    assert isinstance(network, NemotronSigmaModel)
    named = SimpleNamespace(
        encoder=network.model,
        diffusion_head=network.lm_head,
        normalized_embedding_matrix=network.normalized_embedding_matrix,
        gamma_endpoints=network.gamma_endpoints,
        register_forward_hook=network.register_forward_hook,
    )
    return SimpleNamespace(network=named, predict=model.predict)


def gemma_reference_network(
    publisher: DiffusionGemmaForBlockDiffusion,
) -> DiffusionGemmaModel:
    """The port holding the publisher's text weights, renamed by hand."""
    raw = json.loads(publisher.config.to_json_string(use_diff=True))
    network = DiffusionGemmaModel(diffusion_gemma_config_from_published(raw))
    state: dict[str, Tensor] = {}
    for name, value in publisher.state_dict().items():
        if name.startswith("model.decoder."):
            state["decoder." + name[len("model.decoder.") :]] = value
        elif name.startswith("model.encoder.language_model."):
            state["encoder." + name[len("model.encoder.language_model.") :]] = value
        elif name == "lm_head.weight":
            state[name] = value
    network.load_state_dict(state, strict=True)
    return network.eval()
