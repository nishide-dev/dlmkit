"""Networks, representations and the composed diffusion language model, all
transformers models.

Importing this subpackage registers every configuration and model class with
``AutoConfig`` and ``AutoModel`` (no ``auto_map``, no remote code), so that
``AutoModel.from_pretrained`` rebuilds a saved DLMKit model once
``dlmkit.models`` has been imported. ``DiffusionLanguageModel.from_pretrained``
also reads the publishers' checkpoints of the supported formats (LLaDA,
Dream, Nemotron-Labs-Diffusion, BD3-LM and DiffusionGemma), listed in
``docs/models/loading.md``, "Reading a publisher's checkpoint with
``from_pretrained``".
"""

from transformers import AutoConfig, AutoModel

from dlmkit.models._network import BackboneNetwork, DiffusionNetwork, NetworkOutput
from dlmkit.models._published import CheckpointOrigin, KnownCheckpoint, PublishedFormat
from dlmkit.models.conversion import convert_checkpoint
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.ddit.modeling_ddit import DDiTModel
from dlmkit.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
)
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaModel,
)
from dlmkit.models.diffusion_language_model import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DiffusionLanguageModelOutput,
)
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.elf.configuration_elf import ELFConfig, ELFRepresentationConfig
from dlmkit.models.elf.modeling_elf import ELFModel, ELFRepresentation
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)
from dlmkit.models.embedding.modeling_embedding import EmbeddingRepresentation
from dlmkit.models.flung.configuration_flung import FLUNGConfig
from dlmkit.models.flung.modeling_flung import FLUNGModel
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.llada.modeling_llada import LLaDAModel
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronDiffusionModel,
)
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronSigmaConfig,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import NemotronSigmaModel
from dlmkit.models.presets import (
    bd3lm_config,
    diffucoder_config,
    diffusion_gemma_config,
    dream_config,
    duo_config,
    elf_config,
    flung_8b_config,
    flung_config,
    llada_config,
    mdlm_config,
    nemotron_diffusion_config,
    nemotron_sigma_config,
    sedd_config,
    udlm_config,
)
from dlmkit.models.transformer.configuration_transformer import TransformerConfig
from dlmkit.models.transformer.modeling_transformer import TransformerModel

__all__ = [
    "BackboneNetwork",
    "CheckpointOrigin",
    "DDiTConfig",
    "DDiTModel",
    "DiffusionGemmaConfig",
    "DiffusionGemmaModel",
    "DiffusionLanguageModel",
    "DiffusionLanguageModelConfig",
    "DiffusionLanguageModelOutput",
    "DiffusionNetwork",
    "DreamConfig",
    "DreamModel",
    "ELFConfig",
    "ELFModel",
    "ELFRepresentation",
    "ELFRepresentationConfig",
    "EmbeddingRepresentation",
    "EmbeddingRepresentationConfig",
    "FLUNGConfig",
    "FLUNGModel",
    "KnownCheckpoint",
    "LLaDAConfig",
    "LLaDAModel",
    "NemotronDiffusionConfig",
    "NemotronDiffusionModel",
    "NemotronSigmaConfig",
    "NemotronSigmaModel",
    "NetworkOutput",
    "PublishedFormat",
    "TransformerConfig",
    "TransformerModel",
    "bd3lm_config",
    "convert_checkpoint",
    "diffucoder_config",
    "diffusion_gemma_config",
    "dream_config",
    "duo_config",
    "elf_config",
    "flung_8b_config",
    "flung_config",
    "llada_config",
    "mdlm_config",
    "nemotron_diffusion_config",
    "nemotron_sigma_config",
    "sedd_config",
    "udlm_config",
]

_MODELS = (
    (DDiTConfig, DDiTModel),
    (TransformerConfig, TransformerModel),
    (ELFConfig, ELFModel),
    (EmbeddingRepresentationConfig, EmbeddingRepresentation),
    (ELFRepresentationConfig, ELFRepresentation),
    (LLaDAConfig, LLaDAModel),
    (DreamConfig, DreamModel),
    (NemotronDiffusionConfig, NemotronDiffusionModel),
    (DiffusionGemmaConfig, DiffusionGemmaModel),
    (FLUNGConfig, FLUNGModel),
    (NemotronSigmaConfig, NemotronSigmaModel),
    (DiffusionLanguageModelConfig, DiffusionLanguageModel),
)

# The publishers' checkpoint formats that DiffusionLanguageModel.from_pretrained
# recognises, as the modules that define them (each a ``FORMAT``). They are
# imported the first time a checkpoint that is not DLMKit's is read, not here.
_PUBLISHED_FORMATS = (
    "dlmkit.models.llada.published",
    "dlmkit.models.dream.published",
    "dlmkit.models.nemotron_diffusion.published",
    "dlmkit.models.ddit.published",
    "dlmkit.models.diffusion_gemma.published",
    "dlmkit.models.flung.published",
    "dlmkit.models.nemotron_sigma.published",
)


def _register() -> None:
    for config, model in _MODELS:
        AutoConfig.register(config.model_type, config, exist_ok=True)
        AutoModel.register(config, model, exist_ok=True)


_register()
