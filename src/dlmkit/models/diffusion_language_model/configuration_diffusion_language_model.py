"""The configuration of the composed diffusion language model."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from transformers import AutoConfig, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit.registry import _SHARING_HINT, JSONValue, to_config

if TYPE_CHECKING:
    from dlmkit.objectives.base import Objective
    from dlmkit.parameterizations.base import Parameterization
    from dlmkit.processes.base import GenerativeProcess
    from dlmkit.samplers.base import Sampler

TIME_INPUTS = ("t", "total_noise")
"""What the network may be conditioned on
(``DiffusionLanguageModelConfig.time_input``)."""

COMPONENTS = ("process", "parameterization", "objective")
"""The components without weights that the configuration holds by registry
configuration, and that ``DiffusionLanguageModel.swap`` replaces."""


def _model_config(value: object, name: str) -> PreTrainedConfig | None:
    """A nested model configuration from a configuration or its dict."""
    if value is None or isinstance(value, PreTrainedConfig):
        return value
    if isinstance(value, Mapping):
        fields = dict(value)
        model_type = fields.pop("model_type", None)
        if not isinstance(model_type, str):
            raise ValueError(f"the {name} configuration has no model_type")
        # The same lookup as AutoConfig.for_model, whose own error lists every
        # registered model_type and not how to make this one known.
        if model_type not in CONFIG_MAPPING:
            raise ValueError(
                f"the {name} configuration has model_type {model_type!r}, for "
                "which no configuration class is registered with transformers' "
                f"AutoConfig; import the module that registers it first, or "
                f"{_SHARING_HINT}"
            )
        return AutoConfig.for_model(model_type, **fields)
    raise TypeError(
        f"{name} must be a PreTrainedConfig or its dict, got {type(value).__name__}"
    )


def _component_config(value: object, name: str) -> dict[str, JSONValue] | None:
    """A component's registry configuration, from the configuration or the
    component."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    return to_config(value)


class DiffusionLanguageModelConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.DiffusionLanguageModel`: one
    ``config.json`` for the whole composed model.

    The parts that hold weights are nested model configurations (each a
    ``PreTrainedConfig`` registered with ``AutoConfig``); the components
    without weights are registry configurations (``{"type": name,
    **arguments}``, see :mod:`dlmkit.registry`)::

        {
          "model_type": "dlmkit_diffusion_language_model",
          "network": {"model_type": "dlmkit_ddit", "hidden_size": 768, ...},
          "representation": null,
          "process": {"type": "masked", "mask_token_id": 50257,
                      "schedule": {"type": "log_linear", "eps": 0.001}},
          "parameterization": {"type": "subs"},
          "objective": {"type": "mdlm", "time_sampler": {...}},
          "sampler": {"type": "masked_ancestral", "time_grid": {...}, ...},
          "time_input": "t"
        }

    Args:
        network: The network's configuration (or its dict, with
            ``model_type``).
        process: The forward process (a registered component or its
            configuration).
        parameterization: The parameterization.
        objective: The objective.
        representation: The representation's configuration, or ``None`` for
            a model whose process runs on tokens.
        sampler: The default sampler (a registered sampler or its
            configuration), or ``None``. The model does not use it;
            :func:`dlmkit.samplers.default_sampler` builds it, so that a
            preset or a saved model names how it is sampled.
        time_input: What the network is conditioned on: ``"t"``, the time
            itself, or ``"total_noise"``, the total noise level
            ``-log alpha_t`` of the discrete family (SEDD's conditioning;
            the process must satisfy ``HasInterpolatingMarginal``).
        **kwargs: The arguments of ``PreTrainedConfig``.

    A component given as an object is written with
    :func:`dlmkit.registry.to_config`, which raises ``ComponentConfigError``
    for an unregistered one. The components are built, and their combination
    checked, when the model is built.

    Raises:
        ValueError: If ``time_input`` is not one of the two names, or a nested
            dict has no ``model_type``.
        TypeError: If a nested configuration is neither a configuration nor a
            dict.
    """

    model_type = "dlmkit_diffusion_language_model"
    sub_configs = {"network": AutoConfig, "representation": AutoConfig}  # noqa: RUF012 - read by transformers as given

    def __init__(
        self,
        network: PreTrainedConfig | Mapping[str, Any] | None = None,
        process: "GenerativeProcess | Mapping[str, JSONValue] | None" = None,
        parameterization: "Parameterization | Mapping[str, JSONValue] | None" = None,
        objective: "Objective | Mapping[str, JSONValue] | None" = None,
        representation: PreTrainedConfig | Mapping[str, Any] | None = None,
        time_input: str = "t",
        sampler: "Sampler | Mapping[str, JSONValue] | None" = None,
        **kwargs: Any,
    ) -> None:
        if time_input not in TIME_INPUTS:
            raise ValueError(
                f"time_input must be one of {TIME_INPUTS}, got {time_input!r}"
            )
        self.network = _model_config(network, "network")
        self.representation = _model_config(representation, "representation")
        self.process = _component_config(process, "process")
        self.parameterization = _component_config(parameterization, "parameterization")
        self.objective = _component_config(objective, "objective")
        self.sampler = _component_config(sampler, "sampler")
        self.time_input = time_input
        super().__init__(**kwargs)
