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

The models under the publishers' names (:class:`MDLM`, :class:`LLaDAModelLM`,
...) hold the network alone and are used with a method of
:mod:`dlmkit.methods`. They are imported on first use and not registered.
``LLaDAConfig``, ``DreamConfig``, ``DreamModel`` and ``ELFConfig`` are the
classes of the composed model's networks here; the publisher-named classes of
the same names are in the families' private modules.
"""

import importlib
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    # The redundant aliases mark the names as re-exported.
    from dlmkit.models.ddit._plain_configuration import BD3LMConfig as BD3LMConfig
    from dlmkit.models.ddit._plain_configuration import MDLMConfig as MDLMConfig
    from dlmkit.models.ddit._plain_configuration import SEDDConfig as SEDDConfig
    from dlmkit.models.ddit._plain_modeling import BD3LM as BD3LM
    from dlmkit.models.ddit._plain_modeling import MDLM as MDLM
    from dlmkit.models.ddit._plain_modeling import SEDD as SEDD
    from dlmkit.models.ddit._plain_udlm_duo import DUO as DUO
    from dlmkit.models.ddit._plain_udlm_duo import UDLM as UDLM
    from dlmkit.models.ddit._plain_udlm_duo import DUOConfig as DUOConfig
    from dlmkit.models.ddit._plain_udlm_duo import UDLMConfig as UDLMConfig
    from dlmkit.models.diffusion_gemma._plain_modeling import (
        DiffusionGemmaWrapper as DiffusionGemmaWrapper,
    )
    from dlmkit.models.elf._plain_modeling import ELF as ELF
    from dlmkit.models.embedding._plain_configuration import (
        EmbeddingDiffusionConfig as EmbeddingDiffusionConfig,
    )
    from dlmkit.models.embedding._plain_modeling import (
        EmbeddingDiffusionModel as EmbeddingDiffusionModel,
    )
    from dlmkit.models.flung._plain_configuration import FlungConfig as FlungConfig
    from dlmkit.models.flung._plain_modeling import FlungModel as FlungModel
    from dlmkit.models.llada._plain_modeling import LLaDAModelLM as LLaDAModelLM
    from dlmkit.models.nemotron_diffusion._plain_configuration import (
        NemotronLabsDiffusionConfig as NemotronLabsDiffusionConfig,
    )
    from dlmkit.models.nemotron_diffusion._plain_modeling import (
        NemotronLabsDiffusionModel as NemotronLabsDiffusionModel,
    )
    from dlmkit.models.nemotron_sigma._plain_configuration import (
        NemotronLabsSigmaConfig as NemotronLabsSigmaConfig,
    )
    from dlmkit.models.nemotron_sigma._plain_modeling import (
        NemotronLabsSigmaModel as NemotronLabsSigmaModel,
    )

_DEFINED_IN = {
    "BD3LM": "dlmkit.models.ddit._plain_modeling",
    "BD3LMConfig": "dlmkit.models.ddit._plain_configuration",
    "DUO": "dlmkit.models.ddit._plain_udlm_duo",
    "DUOConfig": "dlmkit.models.ddit._plain_udlm_duo",
    "DiffusionGemmaWrapper": "dlmkit.models.diffusion_gemma._plain_modeling",
    "ELF": "dlmkit.models.elf._plain_modeling",
    "EmbeddingDiffusionConfig": "dlmkit.models.embedding._plain_configuration",
    "EmbeddingDiffusionModel": "dlmkit.models.embedding._plain_modeling",
    "FlungConfig": "dlmkit.models.flung._plain_configuration",
    "FlungModel": "dlmkit.models.flung._plain_modeling",
    "LLaDAModelLM": "dlmkit.models.llada._plain_modeling",
    "MDLM": "dlmkit.models.ddit._plain_modeling",
    "MDLMConfig": "dlmkit.models.ddit._plain_configuration",
    "NemotronLabsDiffusionConfig": (
        "dlmkit.models.nemotron_diffusion._plain_configuration"
    ),
    "NemotronLabsDiffusionModel": "dlmkit.models.nemotron_diffusion._plain_modeling",
    "NemotronLabsSigmaConfig": "dlmkit.models.nemotron_sigma._plain_configuration",
    "NemotronLabsSigmaModel": "dlmkit.models.nemotron_sigma._plain_modeling",
    "SEDD": "dlmkit.models.ddit._plain_modeling",
    "SEDDConfig": "dlmkit.models.ddit._plain_configuration",
    "UDLM": "dlmkit.models.ddit._plain_udlm_duo",
    "UDLMConfig": "dlmkit.models.ddit._plain_udlm_duo",
}
"""The publisher-named models, DLMKit's model of an embedding table with a
network over continuous states and the wrapper of DiffusionGemma: the module
that defines each, imported on first use. The model of Nemotron-Labs-Diffusion
imports ``dlmkit.methods``, whose modules import this package, so importing it
here would make a cycle."""

__all__ = [
    "BD3LM",
    "DUO",
    "ELF",
    "MDLM",
    "SEDD",
    "UDLM",
    "BD3LMConfig",
    "BackboneNetwork",
    "CheckpointOrigin",
    "DDiTConfig",
    "DDiTModel",
    "DUOConfig",
    "DiffusionGemmaConfig",
    "DiffusionGemmaModel",
    "DiffusionGemmaWrapper",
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
    "EmbeddingDiffusionConfig",
    "EmbeddingDiffusionModel",
    "EmbeddingRepresentation",
    "EmbeddingRepresentationConfig",
    "FLUNGConfig",
    "FLUNGModel",
    "FlungConfig",
    "FlungModel",
    "KnownCheckpoint",
    "LLaDAConfig",
    "LLaDAModel",
    "LLaDAModelLM",
    "MDLMConfig",
    "NemotronDiffusionConfig",
    "NemotronDiffusionModel",
    "NemotronLabsDiffusionConfig",
    "NemotronLabsDiffusionModel",
    "NemotronLabsSigmaConfig",
    "NemotronLabsSigmaModel",
    "NemotronSigmaConfig",
    "NemotronSigmaModel",
    "NetworkOutput",
    "PublishedFormat",
    "SEDDConfig",
    "TransformerConfig",
    "TransformerModel",
    "UDLMConfig",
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


def __getattr__(name: str) -> Any:
    module = _DEFINED_IN.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


_register()
