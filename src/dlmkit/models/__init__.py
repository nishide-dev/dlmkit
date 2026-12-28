"""Models under the publishers' names, and DLMKit's own networks, all
transformers models.

Importing this subpackage registers the publisher-named models (:class:`MDLM`,
:class:`LLaDAModelLM`, ...) and :class:`EmbeddingDiffusionModel` with
``AutoConfig`` and ``AutoModel`` (no ``auto_map``, no remote code).
``AutoModel.from_pretrained`` then reads a saved model of these classes, and a
publisher's checkpoint whose ``model_type`` is one of theirs. The import raises
``ValueError`` when one of these ``model_type`` is already registered with
another class. DLMKit's own networks (:class:`TransformerModel`,
:class:`DDiTModel`, ...) are not registered: read a saved one with the
``from_pretrained`` of its class. So is :class:`DiffusionGemmaForBlockDiffusion`,
a subclass of transformers' class of the same name: the Auto classes keep giving
transformers' classes for its ``model_type``, which DLMKit's samplers do not
take.

A model holds the network; :class:`ELF` also holds its frozen encoder and its
unembedding, and :class:`EmbeddingDiffusionModel` its embedding table. The
process, the parameterization and the objective are not in the model: it is used
with a method of :mod:`dlmkit.methods`. :func:`convert_checkpoint` converts the
two published checkpoints that are not in transformers' layout into these
models.
"""

from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit.models._convert_checkpoint import convert_checkpoint
from dlmkit.models._generate import DiffusionGenerateOutput
from dlmkit.models._network import DiffusionModelOutput, DiffusionPreTrainedModel
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.ddit.configuration_published_ddit import (
    BD3LMConfig,
    MDLMConfig,
    SEDDConfig,
)
from dlmkit.models.ddit.modeling_ddit import DDiTModel
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, MDLM, SEDD
from dlmkit.models.ddit.modeling_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaForBlockDiffusion,
)
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.elf.configuration_elf import ELFConfig
from dlmkit.models.elf.modeling_elf import ELF
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)
from dlmkit.models.embedding.configuration_embedding_diffusion import (
    EmbeddingDiffusionConfig,
)
from dlmkit.models.embedding.modeling_embedding import EmbeddingRepresentation
from dlmkit.models.embedding.modeling_embedding_diffusion import (
    EmbeddingDiffusionModel,
)
from dlmkit.models.flung.configuration_flung import FlungConfig
from dlmkit.models.flung.modeling_flung import FlungModel
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.llada.modeling_llada import LLaDAModelLM
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronLabsSigmaConfig,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import (
    NemotronLabsSigmaModel,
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
    "DDiTConfig",
    "DDiTModel",
    "DUOConfig",
    "DiffusionGemmaForBlockDiffusion",
    "DiffusionGenerateOutput",
    "DiffusionModelOutput",
    "DiffusionPreTrainedModel",
    "DreamConfig",
    "DreamModel",
    "ELFConfig",
    "EmbeddingDiffusionConfig",
    "EmbeddingDiffusionModel",
    "EmbeddingRepresentation",
    "EmbeddingRepresentationConfig",
    "FlungConfig",
    "FlungModel",
    "LLaDAConfig",
    "LLaDAModelLM",
    "MDLMConfig",
    "NemotronLabsDiffusionConfig",
    "NemotronLabsDiffusionModel",
    "NemotronLabsSigmaConfig",
    "NemotronLabsSigmaModel",
    "SEDDConfig",
    "TransformerConfig",
    "TransformerModel",
    "UDLMConfig",
    "convert_checkpoint",
]

_MODELS = (
    (LLaDAConfig, LLaDAModelLM),
    (DreamConfig, DreamModel),
    (NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel),
    (FlungConfig, FlungModel),
    (EmbeddingDiffusionConfig, EmbeddingDiffusionModel),
    (MDLMConfig, MDLM),
    (UDLMConfig, UDLM),
    (DUOConfig, DUO),
    (BD3LMConfig, BD3LM),
    (SEDDConfig, SEDD),
    (ELFConfig, ELF),
    (NemotronLabsSigmaConfig, NemotronLabsSigmaModel),
)
"""The configurations and models that importing this package registers: those
under the publishers' ``model_type``, and DLMKit's model of an embedding table
with a network over continuous states."""


def _register() -> None:
    """Register :data:`_MODELS` with ``AutoConfig`` and ``AutoModel``.

    transformers' ``register`` refuses only the types of transformers itself; a
    type that another library registered it replaces without a word. So both
    are looked up first, and nothing is registered when one is taken.
    Registering the same classes again, as reloading this package does, is
    allowed. Classes that a second execution of their module defines are others,
    and are refused: importing DLMKit anew needs a new process.

    Raises:
        ValueError: If a ``model_type`` is registered with another
            configuration, or a configuration with another model.
    """
    for config, model in _MODELS:
        if config.model_type in CONFIG_MAPPING:
            found = CONFIG_MAPPING[config.model_type]
            if found is not config:
                raise ValueError(
                    f"dlmkit.models cannot register {config}: the model_type "
                    f"{config.model_type!r} is already registered with {found}"
                )
        # What was registered, not transformers' own models, which are looked up
        # by the name of the configuration.
        other = AutoModel._model_mapping._extra_content.get(config, model)
        if other is not model:
            raise ValueError(
                f"dlmkit.models cannot register {model}: the configuration "
                f"{config} is already registered with {other}"
            )
    for config, model in _MODELS:
        AutoConfig.register(config.model_type, config, exist_ok=True)
        AutoModel.register(config, model, exist_ok=True)


_register()
