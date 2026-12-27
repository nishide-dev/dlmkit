"""Networks, representations and the composed diffusion language model, all
transformers models.

Importing this subpackage registers every configuration and model class with
``AutoConfig`` and ``AutoModel`` (no ``auto_map``, no remote code): those under
the publishers' names (:class:`MDLM`, :class:`LLaDAModelLM`, ...), DLMKit's own
and those of the composed model. ``AutoModel.from_pretrained`` then reads a
saved model of these classes, and a publisher's checkpoint whose ``model_type``
is one of theirs. The import raises ``ValueError`` when one of these
``model_type`` is already registered with another class.

The models under the publishers' names hold the network alone and are used with
a method of :mod:`dlmkit.methods`. :func:`convert_checkpoint` converts the two
published checkpoints that are not in transformers' layout into them.
``LLaDAConfig``, ``DreamConfig``, ``DreamModel`` and ``ELFConfig`` are the
classes of the composed model's networks here; the publisher-named classes of
the same names are in the families' private modules, and are the ones
registered under the publishers' ``model_type``.

``DiffusionLanguageModel.from_pretrained`` reads the publishers' checkpoints of
LLaDA, Dream, Nemotron-Labs-Diffusion, BD3-LM and DiffusionGemma into the
composed model (``docs/models/loading.md``, "Reading a publisher's checkpoint
with ``from_pretrained``").
"""

from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit.models._convert_checkpoint import convert_checkpoint
from dlmkit.models._network import BackboneNetwork, DiffusionNetwork, NetworkOutput
from dlmkit.models._published import CheckpointOrigin, KnownCheckpoint, PublishedFormat
from dlmkit.models.ddit._plain_configuration import BD3LMConfig, MDLMConfig, SEDDConfig
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM, SEDD
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.ddit.modeling_ddit import DDiTModel
from dlmkit.models.diffusion_gemma._plain_modeling import (
    DiffusionGemmaWrapper,
)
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
from dlmkit.models.dream._plain_configuration import DreamConfig as _DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel as _DreamModel
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.elf._plain_configuration import ELFConfig as _ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.elf.configuration_elf import ELFConfig, ELFRepresentationConfig
from dlmkit.models.elf.modeling_elf import ELFModel, ELFRepresentation
from dlmkit.models.embedding._plain_configuration import (
    EmbeddingDiffusionConfig,
)
from dlmkit.models.embedding._plain_modeling import (
    EmbeddingDiffusionModel,
)
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)
from dlmkit.models.embedding.modeling_embedding import EmbeddingRepresentation
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.models.flung.configuration_flung import FLUNGConfig
from dlmkit.models.flung.modeling_flung import FLUNGModel
from dlmkit.models.llada._plain_configuration import LLaDAConfig as _LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.llada.modeling_llada import LLaDAModel
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronDiffusionModel,
)
from dlmkit.models.nemotron_sigma._plain_configuration import (
    NemotronLabsSigmaConfig,
)
from dlmkit.models.nemotron_sigma._plain_modeling import (
    NemotronLabsSigmaModel,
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
    # Under the publishers' model types, and DLMKit's model of an embedding table
    # with a network over continuous states.
    (_LLaDAConfig, LLaDAModelLM),
    (_DreamConfig, _DreamModel),
    (NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel),
    (FlungConfig, FlungModel),
    (EmbeddingDiffusionConfig, EmbeddingDiffusionModel),
    (MDLMConfig, MDLM),
    (UDLMConfig, UDLM),
    (DUOConfig, DUO),
    (BD3LMConfig, BD3LM),
    (SEDDConfig, SEDD),
    (_ELFConfig, ELF),
    (NemotronLabsSigmaConfig, NemotronLabsSigmaModel),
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


def _name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _register() -> None:
    """Register :data:`_MODELS` with ``AutoConfig`` and ``AutoModel``.

    transformers' ``register`` refuses only the types of transformers itself; a
    type that another library registered it replaces without a word. So both
    are looked up first, and nothing is registered when one is taken. A class
    of the same name from the same module is DLMKit's own, defined again by a
    second import of its module.

    Raises:
        ValueError: If a ``model_type`` is registered with another
            configuration, or a configuration with another model.
    """
    for config, model in _MODELS:
        if config.model_type in CONFIG_MAPPING:
            found = CONFIG_MAPPING[config.model_type]
            if _name(found) != _name(config):
                raise ValueError(
                    f"dlmkit.models cannot register {_name(config)}: the model_type "
                    f"{config.model_type!r} is already registered with {_name(found)}"
                )
        # What was registered, not transformers' own models: those are looked up
        # by the name of the configuration, which one of DLMKit's shares.
        other = AutoModel._model_mapping._extra_content.get(config, model)
        if _name(other) != _name(model):
            raise ValueError(
                f"dlmkit.models cannot register {_name(model)}: the configuration "
                f"{_name(config)} is already registered with {_name(other)}"
            )
    for config, model in _MODELS:
        AutoConfig.register(config.model_type, config, exist_ok=True)
        AutoModel.register(config, model, exist_ok=True)


_register()
