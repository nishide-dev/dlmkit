"""The registration of the publisher-named models with transformers' Auto
classes (private).

Importing DLMKit registers none of them: ``register_plain_models()`` does,
when it is called.
"""

from transformers import AutoConfig, AutoModel, PreTrainedConfig, PreTrainedModel

from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM

PLAIN_MODELS: tuple[tuple[type[PreTrainedConfig], type[PreTrainedModel]], ...] = (
    (LLaDAConfig, LLaDAModelLM),
)
"""The publisher-named configuration and model classes, in pairs."""


def register_plain_models() -> None:
    """Register the classes of :data:`PLAIN_MODELS` with ``AutoConfig`` (under
    their ``model_type``) and ``AutoModel``, for this process. Calling it
    again changes nothing."""
    for config, model in PLAIN_MODELS:
        AutoConfig.register(config.model_type, config, exist_ok=True)
        AutoModel.register(config, model, exist_ok=True)
