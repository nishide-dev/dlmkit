"""Networks, representations and the composed diffusion language model, all
transformers models.

Importing this subpackage registers every configuration and model class with
``AutoConfig`` and ``AutoModel`` (no ``auto_map``, no remote code), so that
``AutoModel.from_pretrained`` rebuilds a saved DLMKit model once
``dlmkit.models`` has been imported.
"""

from transformers import AutoConfig, AutoModel

from dlmkit.models._network import BackboneNetwork, DiffusionNetwork, NetworkOutput
from dlmkit.models.conversion import convert_legacy_state_dict, load_published
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.ddit.modeling_ddit import DDiTModel
from dlmkit.models.diffusion_lm.configuration_diffusion_lm import DiffusionLMConfig
from dlmkit.models.diffusion_lm.modeling_diffusion_lm import (
    DiffusionLMModel,
    DiffusionLMOutput,
)
from dlmkit.models.elf.configuration_elf import ELFConfig, ELFRepresentationConfig
from dlmkit.models.elf.modeling_elf import ELFModel, ELFRepresentation
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)
from dlmkit.models.embedding.modeling_embedding import EmbeddingRepresentation
from dlmkit.models.presets import elf_config, mdlm_config, sedd_config
from dlmkit.models.transformer.configuration_transformer import TransformerConfig
from dlmkit.models.transformer.modeling_transformer import TransformerModel

__all__ = [
    "BackboneNetwork",
    "DDiTConfig",
    "DDiTModel",
    "DiffusionLMConfig",
    "DiffusionLMModel",
    "DiffusionLMOutput",
    "DiffusionNetwork",
    "ELFConfig",
    "ELFModel",
    "ELFRepresentation",
    "ELFRepresentationConfig",
    "EmbeddingRepresentation",
    "EmbeddingRepresentationConfig",
    "NetworkOutput",
    "TransformerConfig",
    "TransformerModel",
    "convert_legacy_state_dict",
    "elf_config",
    "load_published",
    "mdlm_config",
    "sedd_config",
]

_MODELS = (
    (DDiTConfig, DDiTModel),
    (TransformerConfig, TransformerModel),
    (ELFConfig, ELFModel),
    (EmbeddingRepresentationConfig, EmbeddingRepresentation),
    (ELFRepresentationConfig, ELFRepresentation),
    (DiffusionLMConfig, DiffusionLMModel),
)


def _register() -> None:
    for config, model in _MODELS:
        AutoConfig.register(config.model_type, config, exist_ok=True)
        AutoModel.register(config, model, exist_ok=True)


_register()
