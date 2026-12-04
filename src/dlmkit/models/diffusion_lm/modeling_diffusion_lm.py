"""The composed diffusion language model: one ``PreTrainedModel``."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self, cast

import torch
from torch import Tensor, nn
from transformers import AutoModel, PreTrainedModel
from transformers.utils import ModelOutput

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import total_noise
from dlmkit.models._layers import bool_mask, reset_module
from dlmkit.models.diffusion_lm.configuration_diffusion_lm import (
    COMPONENTS,
    DiffusionLMConfig,
)
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasInterpolatingMarginal, check_components, unsatisfied
from dlmkit.registry import from_config, to_config
from dlmkit.types import DiffusionState, Prediction

_KINDS: dict[str, type] = {
    "process": GenerativeProcess,
    "parameterization": Parameterization,
    "objective": Objective,
}

_LOADING_OPTIONS = ("cache_dir", "token", "local_files_only", "proxies")
"""Options of ``from_pretrained`` passed on to the reading of a referenced
pretrained part (the encoder of ELF)."""

IGNORE_INDEX = -100
"""The label of a position that the loss leaves out, as in transformers."""


@dataclass
class DiffusionLMOutput(ModelOutput):
    """The output of :class:`DiffusionLMModel`.

    In training (``forward`` with clean sequences), ``loss`` and ``metrics``;
    in prediction (``forward`` with ``timesteps``), the fields of the
    prediction that the parameterization fills.

    Attributes:
        loss: The objective's scalar loss.
        metrics: The objective's metrics, by name.
        log_probs: Log-probabilities over clean tokens, ``[B, L, V]``.
        x0: The predicted clean continuous state, ``[B, L, D]``.
        log_score: The log-score, ``[B, L, V]``.
    """

    loss: Tensor | None = None
    metrics: dict[str, Tensor] | None = None
    log_probs: Tensor | None = None
    x0: Tensor | None = None
    log_score: Tensor | None = None


def _total_noise(process: object, t: Tensor) -> tuple[Tensor, Tensor]:
    """``total_noise`` of the process's schedule at ``t``, in float64 and float32.

    The time is made float64 and the value computed in float64 with autocast
    disabled, then rounded to float32. The caller has checked that the process
    satisfies ``HasInterpolatingMarginal``.
    """
    schedule = cast(HasInterpolatingMarginal, process).schedule
    with torch.autocast(device_type=t.device.type, enabled=False):
        value = total_noise(schedule.one_minus_alpha(t.double()))
    return value, value.float()


def check_assembly(
    *,
    network: nn.Module,
    representation: nn.Module | None,
    process: object,
    parameterization: object,
    objective: Objective,
    time_input: str,
) -> None:
    """Check that the parts of a composed model fit together.

    In this order: :func:`dlmkit.protocols.check_components` (the objective's
    and the parameterization's declarations); for ``time_input =
    "total_noise"``, a process that satisfies ``HasInterpolatingMarginal`` and
    a total noise at ``t = 1`` that is finite in float64 and in float32; the
    settings that two parts hold each, when both expose them: the network's
    ``vocab_size`` equals the process's and contains its ``mask_token_id``,
    and the network's ``embedding_dim`` equals the representation's; last,
    the network and the objective read and build the same ``state_type``
    (when either has one).

    Raises:
        IncompatibleComponentsError: If the parts do not fit.
        TypeError, ValueError: For malformed declarations (see
            ``check_components``).
    """
    check_components(
        process=process,
        parameterization=parameterization,
        objective=objective,
        representation=representation,
    )
    network_name = type(network).__name__
    process_name = type(process).__name__
    if time_input == "total_noise":
        problems = unsatisfied(process, HasInterpolatingMarginal)
        if problems:
            raise IncompatibleComponentsError(
                "time_input 'total_noise' requires a process satisfying "
                f"HasInterpolatingMarginal, but {process_name} does not: "
                f"{'; '.join(problems)}"
            )
        value, rounded = _total_noise(process, torch.ones(1, dtype=torch.float64))
        if not (math.isfinite(float(value[0])) and math.isfinite(float(rounded[0]))):
            raise IncompatibleComponentsError(
                f"time_input 'total_noise' needs a finite total noise at t = 1, but "
                f"the schedule of {process_name} gives {float(value[0])} in float64 "
                f"({float(rounded[0])} in float32); use an eps above 0 that float64 "
                "resolves, such as 1e-3"
            )
    vocab_size = getattr(network, "vocab_size", None)
    if vocab_size is not None:
        process_vocab_size = getattr(process, "vocab_size", None)
        if process_vocab_size is not None and process_vocab_size != vocab_size:
            raise IncompatibleComponentsError(
                f"{network_name} has vocab_size {vocab_size} but {process_name} has "
                f"vocab_size {process_vocab_size}; they must be equal"
            )
        mask_token_id = getattr(process, "mask_token_id", None)
        if mask_token_id is not None and not 0 <= mask_token_id < vocab_size:
            raise IncompatibleComponentsError(
                f"{process_name} has mask_token_id {mask_token_id}, outside "
                f"[0, {vocab_size}) given by {network_name}'s vocab_size"
            )
    embedding_dim = getattr(network, "embedding_dim", None)
    representation_dim = getattr(representation, "embedding_dim", None)
    if (
        embedding_dim is not None
        and representation_dim is not None
        and embedding_dim != representation_dim
    ):
        raise IncompatibleComponentsError(
            f"{network_name} has embedding_dim {embedding_dim} but "
            f"{type(representation).__name__} has embedding_dim "
            f"{representation_dim}; they must be equal"
        )
    network_state = getattr(network, "state_type", DiffusionState)
    objective_state = getattr(objective, "state_type", DiffusionState)
    if network_state is not objective_state:
        raise IncompatibleComponentsError(
            f"{network_name} reads {network_state.__name__} but "
            f"{type(objective).__name__} builds {objective_state.__name__}; they "
            "must be the same class"
        )


class DiffusionLMModel(PreTrainedModel):
    """A diffusion language model composed of a process, a network, a
    parameterization, an objective and an optional representation, as one
    ``PreTrainedModel`` with one configuration (:class:`DiffusionLMConfig`).

    ``__init__`` rebuilds every part from the configuration: the network and
    the representation (``PreTrainedModel``s, children ``network`` and
    ``representation``) with ``AutoModel.from_config``, the components without
    weights (children ``process``, ``parameterization``, ``objective``) with
    :func:`dlmkit.registry.from_config`. The combination is checked
    (:func:`check_assembly`) when the model is built and when a component is
    swapped, and an incompatible one raises ``IncompatibleComponentsError``.

    - ``predict(state)`` is the way from a state to a prediction: the network's
      raw output with the parameterization applied. Objectives and samplers
      call it, never the network.
    - ``forward`` computes the loss (``model(input_ids=...).loss``), so the
      standard training loops (``Trainer``, DDP) need no glue; with
      ``timesteps`` it returns the prediction for a noisy state instead.
    - ``swap(objective=...)`` replaces a component in one line and writes it
      to the configuration, so that ``save_pretrained`` saves it.

    The components are read-only attributes: assign them with :meth:`swap`.
    """

    config_class = DiffusionLMConfig
    config: DiffusionLMConfig
    main_input_name = "input_ids"

    network: PreTrainedModel
    representation: PreTrainedModel | None
    process: GenerativeProcess
    parameterization: Parameterization
    objective: Objective

    def __init__(self, config: DiffusionLMConfig) -> None:
        super().__init__(config)
        if config.network is None:
            raise ValueError("DiffusionLMConfig has no network")
        missing = [name for name in COMPONENTS if getattr(config, name) is None]
        if missing:
            raise ValueError(f"DiffusionLMConfig has no {', '.join(missing)}")
        dtype = torch.get_default_dtype()
        self.network = AutoModel.from_config(config.network, dtype=dtype)
        # One configuration object for the nested model and the composed one,
        # so that a change of either is saved.
        config.network = self.network.config
        if config.representation is None:
            self.representation = None
        else:
            self.representation = AutoModel.from_config(
                config.representation, dtype=dtype
            )
            config.representation = self.representation.config
        # from_pretrained runs __init__ under torch.device("meta"); the
        # components are built and checked on the CPU, since the checks read
        # numbers from the schedules (they hold no weights).
        with torch.device("cpu"):
            parts = {
                name: self._build(name, getattr(config, name)) for name in COMPONENTS
            }
            check_assembly(
                network=self.network,
                representation=self.representation,
                time_input=config.time_input,
                **parts,
            )
        for name, part in parts.items():
            self._modules[name] = part
        self.post_init()
        self.__dict__["_assembled"] = True

    @staticmethod
    def _build(name: str, value: object) -> Any:
        """The component ``name`` from its configuration, or as given."""
        component = from_config(value) if isinstance(value, Mapping) else value
        kind = _KINDS[name]
        if not isinstance(component, kind):
            raise TypeError(
                f"{name} must be a {kind.__name__}, got {type(component).__name__}"
            )
        return component

    def __setattr__(self, name: str, value: Any) -> None:
        if name in COMPONENTS and self.__dict__.get("_assembled", False):
            raise AttributeError(
                f"{name} is replaced with model.swap({name}=...), which checks the "
                "combination and records it in the configuration"
            )
        super().__setattr__(name, value)

    def _init_weights(self, module: nn.Module) -> None:
        reset_module(module)

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Self:
        """``PreTrainedModel.from_pretrained``, then each part that references
        pretrained weights reads them, and frozen parts are frozen again.

        transformers builds the nested models with their ``__init__``, not
        their ``from_pretrained``, and loading resets ``requires_grad``; both
        are completed here (``load_referenced_weights`` of the network and
        the representation, when they have it). ``cache_dir``, ``token``,
        ``local_files_only`` and ``proxies`` are passed on to that reading.
        """
        model = super().from_pretrained(*args, **kwargs)
        options = {key: kwargs[key] for key in _LOADING_OPTIONS if key in kwargs}
        model.load_referenced_weights(**options)
        return model

    def load_referenced_weights(self, **kwargs: Any) -> None:
        """Read the weights of the parts referenced by source and revision (the
        frozen encoder of ELF) and freeze the frozen parts again.

        ``from_pretrained`` calls it; call it after building a model from a
        configuration whose parts reference pretrained weights, which
        building alone never downloads.

        Args:
            **kwargs: Passed to the parts' readers (``token``,
                ``local_files_only``, ...).
        """
        for part in (self.network, self.representation):
            load = getattr(part, "load_referenced_weights", None)
            if callable(load):
                load(**kwargs)

    def get_input_embeddings(self) -> nn.Module:
        """The network's first layer (its token embedding, or the projection of
        a continuous state)."""
        return self.network.get_input_embeddings()

    def swap(self, **components: Any) -> Self:
        """Replace components, check the result and record it in the
        configuration.

        Each keyword is ``process``, ``parameterization`` or ``objective``,
        given as a component or as its registry configuration. The new
        combination is checked as at construction; if it is rejected, or a
        component cannot be written to a configuration (an unregistered
        class), nothing changes. The new components take the model's
        training mode.

        Returns:
            The model itself.

        Raises:
            TypeError: For an unknown keyword or a component of the wrong kind.
            IncompatibleComponentsError: If the combination is rejected.
            dlmkit.registry.ComponentConfigError: If a component cannot be
                written to (or built from) a configuration.
        """
        unknown = sorted(set(components) - set(COMPONENTS))
        if unknown:
            raise TypeError(
                f"swap() replaces {', '.join(COMPONENTS)}; got {', '.join(unknown)}"
            )
        with torch.device("cpu"):
            new = {name: self._build(name, value) for name, value in components.items()}
            configs = {name: to_config(part) for name, part in new.items()}
            parts = {name: new.get(name, getattr(self, name)) for name in COMPONENTS}
            check_assembly(
                network=self.network,
                representation=self.representation,
                time_input=self.config.time_input,
                **parts,
            )
        for name, part in new.items():
            part.train(self.training)
            self._modules[name] = part
            setattr(self.config, name, configs[name])
        return self

    def predict(self, state: DiffusionState) -> Prediction:
        """The prediction for ``state``: the parameterization applied to the
        network's raw output.

        The network is called with the state (``input_ids`` or ``latents``),
        its time input (``state.t``, or with ``time_input = "total_noise"`` the
        total noise of the process at ``state.t``, computed in float64 and
        rounded to float32), the validity mask, and the fields of the state
        that it reads (``state_inputs``). The parameterization receives the
        state itself. Every field that the parameterization lists in
        ``provides`` is filled.

        Raises:
            TypeError: If the state is not of the class the network reads.
            ValueError: If the total noise is not finite at a time of
                ``state.t``.
            IncompatibleComponentsError: If the parameterization returned a
                prediction without a field it declares.
        """
        network = self.network
        state_type = getattr(network, "state_type", DiffusionState)
        if not isinstance(state, state_type):
            raise TypeError(
                f"{type(network).__name__} reads {state_type.__name__}, got "
                f"{type(state).__name__}"
            )
        time = state.t
        if self.config.time_input == "total_noise":
            value, rounded = _total_noise(self.process, state.t)
            bad = ~(torch.isfinite(value) & torch.isfinite(rounded))
            if bool(bad.any()):
                i = int(bad.nonzero()[0, 0])
                raise ValueError(
                    f"the total noise is not finite at t[{i}] = {state.t[i].item()}"
                )
            time = rounded
        inputs: dict[str, Any] = {
            "timesteps": time,
            "attention_mask": state.attention_mask,
        }
        if getattr(network, "reads_tokens", True):
            inputs["input_ids"] = state.x
        else:
            inputs["latents"] = state.x
        for argument, field in getattr(network, "state_inputs", {}).items():
            inputs[argument] = getattr(state, field)
        raw = network(**inputs).logits
        prediction = self.parameterization(raw, state, process=self.process)
        for field in self.parameterization.provides:
            if getattr(prediction, field) is None:
                raise IncompatibleComponentsError(
                    f"{type(self.parameterization).__name__} declares {field} in "
                    "`provides` but returned a prediction without it"
                )
        return prediction

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        labels: Tensor | None = None,
        generator: torch.Generator | None = None,
        timesteps: Tensor | None = None,
        latents: Tensor | None = None,
        **state_fields: Tensor,
    ) -> DiffusionLMOutput:
        """The loss on clean sequences, or the prediction for a noisy state.

        Training (no ``timesteps``): the clean sequences are ``labels`` when
        given, else ``input_ids``. A label of ``-100`` (transformers' ignored
        label) marks a position that the loss leaves out, like padding in
        ``attention_mask``. The objective draws its times and noise from
        ``generator``; ``None`` draws them from torch's default generator of
        the device (so ``transformers.set_seed``, or the ``seed`` of
        ``Trainer``, makes a run reproducible; every process of a distributed
        run then draws the same numbers unless it is seeded differently).
        Dropout always draws from the default generator.

        Prediction (``timesteps`` given): the state ``input_ids`` (tokens) or
        ``latents`` (continuous) at ``timesteps``, with the extra fields of the
        state the network reads as keywords (ELF: ``decode``,
        ``self_condition``, ``guidance_scale``); returns the prediction's
        fields.

        Raises:
            ValueError: If the inputs of the chosen mode are missing.
            TypeError: If extra keywords are given in training.
        """
        mask = bool_mask(attention_mask)
        if timesteps is None:
            if state_fields or latents is not None:
                names = sorted(
                    {*state_fields, *(["latents"] if latents is not None else [])}
                )
                raise TypeError(
                    f"{', '.join(names)} are inputs of a prediction (with timesteps)"
                )
            if labels is not None:
                ignored = labels == IGNORE_INDEX
                clean = labels.masked_fill(ignored, 0)
                if bool(ignored.any()):
                    mask = ~ignored if mask is None else mask & ~ignored
            elif input_ids is not None:
                clean = input_ids
            else:
                raise ValueError("give the clean sequences as input_ids or labels")
            out = self.objective(self, clean, mask, generator=generator)
            return DiffusionLMOutput(loss=out.loss, metrics=out.metrics)
        network = self.network
        x = input_ids if getattr(network, "reads_tokens", True) else latents
        if x is None:
            raise ValueError("give the noisy state as input_ids or latents")
        state_type = getattr(network, "state_type", DiffusionState)
        state = state_type(x=x, t=timesteps, attention_mask=mask, **state_fields)
        prediction = self.predict(state)
        return DiffusionLMOutput(
            log_probs=prediction.log_probs,
            x0=prediction.x0,
            log_score=prediction.log_score,
        )
