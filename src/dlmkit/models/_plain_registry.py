"""The registration of the plain models (the publisher-named ones and DLMKit's
model of an embedding table with a network over continuous states) with
transformers' Auto classes (private).

Importing DLMKit registers none of them: ``register_plain_models()`` does,
when it is called.
"""

from transformers import AutoConfig, AutoModel, PreTrainedConfig, PreTrainedModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit.models.ddit._plain_configuration import (
    BD3LMConfig,
    MDLMConfig,
    SEDDConfig,
)
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM, SEDD
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.models.dream._plain_configuration import DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel

PLAIN_MODELS: tuple[tuple[type[PreTrainedConfig], type[PreTrainedModel]], ...] = (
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
"""The publisher-named configuration and model classes, and DLMKit's plain
model of an embedding table with a network over continuous states, in
pairs."""


def register_plain_models() -> None:
    """Register the classes of :data:`PLAIN_MODELS` with ``AutoConfig`` (under
    their ``model_type``) and ``AutoModel``, for this process. Calling it
    again changes nothing.

    Raises:
        ValueError: If a ``model_type`` or a configuration class is already
            registered with other classes (another library's), which this
            would replace for the whole process; nothing is registered then.
    """
    for config, model in PLAIN_MODELS:
        if config.model_type in CONFIG_MAPPING:
            registered = CONFIG_MAPPING[config.model_type]
            if registered is not config:
                raise ValueError(
                    f"model_type {config.model_type!r} is already registered "
                    f"with {registered.__module__}.{registered.__qualname__}"
                )
        if config in AutoModel._model_mapping:
            registered_model = AutoModel._model_mapping[config]
            if registered_model is not model:
                raise ValueError(
                    f"{config.__qualname__} is already registered with "
                    f"{registered_model!r}"
                )
    for config, model in PLAIN_MODELS:
        AutoConfig.register(config.model_type, config, exist_ok=True)
        AutoModel.register(config, model, exist_ok=True)
