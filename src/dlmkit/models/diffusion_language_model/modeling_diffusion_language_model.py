"""The composed diffusion language model: one ``PreTrainedModel``."""

import inspect
import math
import operator
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, cast

import torch
from torch import Tensor, nn
from transformers import AutoModel, DynamicCache, PreTrainedModel
from transformers.cache_utils import DynamicLayer
from transformers.utils import ModelOutput

from dlmkit._optional import import_optional
from dlmkit._time_shapes import (
    PER_POSITION,
    PER_ROW,
    SINGLE,
    classify_time,
    layout_of,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import total_noise
from dlmkit.models._layers import bool_mask, reset_module
from dlmkit.models._loading import hub_options, load_with_info
from dlmkit.models._network import refuse_resizing
from dlmkit.models._prefix_cache import (
    check_cache,
    check_committed,
    layer_lengths,
    restore,
)
from dlmkit.models._published import CheckpointOrigin
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import (
    PROCESS_CAPABILITIES,
    HasInterpolatingMarginal,
    _declared,
    _effective_capabilities,
    _positionwise_holds,
    check_capabilities,
    check_components,
    declared_guarantees,
    unsatisfied,
)
from dlmkit.registry import from_config, to_config
from dlmkit.types import DiffusionState, Prediction, _check_layout

from .configuration_diffusion_language_model import (
    COMPONENTS,
    DiffusionLanguageModelConfig,
)

if TYPE_CHECKING:
    from dlmkit.samplers.base import Sampler, SamplerOutput
    from dlmkit.samplers.steps import StepSampler

_KINDS: dict[str, type] = {
    "process": GenerativeProcess,
    "parameterization": Parameterization,
    "objective": Objective,
}

IGNORE_INDEX = -100
"""The label of a position that the loss leaves out, as in transformers."""


@dataclass
class DiffusionLanguageModelOutput(ModelOutput):
    """The output of :class:`DiffusionLanguageModel`.

    In training (``forward`` with clean sequences), ``loss`` and ``metrics``;
    in prediction (``forward`` with ``timestep``), the fields of the
    prediction that the parameterization fills.

    Attributes:
        loss: The objective's scalar loss.
        metrics: The objective's metrics, by name.
        log_probs: Log-probabilities over clean tokens, ``[B, L, V]``.
        x0: The predicted clean continuous state, ``[B, L, D]``.
        log_score: The log-score, ``[B, L, V]``.
        logits: The network's raw logits over clean tokens, ``[B, L, V]``, in
            the network's dtype, when the parameterization provides them (the
            softmax parameterization of the LLaDA and Dream presets);
            ``None`` otherwise. It is the field that transformers' models
            name ``logits``.
    """

    loss: Tensor | None = None
    metrics: dict[str, Tensor] | None = None
    log_probs: Tensor | None = None
    x0: Tensor | None = None
    log_score: Tensor | None = None
    logits: Tensor | None = None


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


# The state fields that reach only a network declaring the capability of the
# same name.
_LAYOUT_FIELDS = (
    "attention_structure",
    "position_ids",
    "self_condition",
    "target_time",
    "clean_tokens",
    "log_snr",
)

# The network arguments that predict fills itself; a network's `state_inputs`
# may not map a state field to one of them, which would replace the checked
# state, time, mask, positions, self-conditioning input, target time, clean
# tokens or log-SNR.
_RESERVED_NETWORK_ARGUMENTS = (
    "input_ids",
    "latents",
    "timestep",
    "attention_mask",
    "position_ids",
    "self_condition",
    "target_time",
    "clean_tokens",
    "log_snr",
)


def _check_state_inputs(network: nn.Module) -> None:
    """Refuse a network whose ``state_inputs`` maps a field to an argument
    that ``predict`` fills itself."""
    taken = sorted(
        set(getattr(network, "state_inputs", {})) & set(_RESERVED_NETWORK_ARGUMENTS)
    )
    if taken:
        raise IncompatibleComponentsError(
            f"{type(network).__name__}.state_inputs maps state fields to "
            f"{', '.join(taken)}, which the model fills itself from the state "
            f"({', '.join(_RESERVED_NETWORK_ARGUMENTS)}); name the network's "
            "argument differently"
        )


def _check_layout_capabilities(network: nn.Module, state: DiffusionState) -> None:
    """Refuse a state whose structure, position ids, self-conditioning input,
    target time, clean tokens, log-SNR or time per position the network does
    not declare on its class (read only when the state has one of them)."""
    wanted = [field for field in _LAYOUT_FIELDS if getattr(state, field) is not None]
    if classify_time("t", state.t, *layout_of(state.x))[0] == PER_POSITION:
        wanted.append("positionwise_time")
    if not wanted:
        return
    declaration, why = _effective_capabilities(network, "forward")
    if not isinstance(declaration, tuple) or not all(
        isinstance(name, str) for name in declaration
    ):
        raise TypeError(
            f"{type(network).__name__}.capabilities must be a tuple of capability "
            f"names, got {declaration!r}"
        )
    needed = [name for name in wanted if name not in declaration]
    if needed:
        raise IncompatibleComponentsError(
            f"the state needs a network with {', '.join(needed)}, but "
            f"{type(network).__name__} declares "
            f"{', '.join(declaration) if declaration else 'none'} in its "
            f"capabilities. {why}".rstrip()
        )


def _network_time(
    name: str, value: Tensor, state: DiffusionState
) -> tuple[str, Tensor]:
    """The kind of the time-like field ``value`` of ``state`` and the form in
    which it reaches the network: a 0-dimensional or ``[1]`` value and one
    per position as given, a single value of higher rank as ``[1]``, one per
    row with singleton dimensions (``[B, 1]``) as ``[B]``."""
    kind, normal = classify_time(name, value, *layout_of(state.x))
    if kind == PER_ROW or (value.dim() > 1 and kind == SINGLE):
        return kind, normal
    return kind, value


def _structured_mask(structure: Tensor, valid: Tensor | None, batch: int) -> Tensor:
    """The network's ``[B, 1, L, L]`` boolean mask: the structure, with the
    padded keys hidden, and every query allowed its own key."""
    length = structure.shape[-1]
    diagonal = torch.eye(length, dtype=torch.bool, device=structure.device)
    if valid is None and bool(structure.diagonal(dim1=-2, dim2=-1).all()):
        return structure.expand(batch, 1, length, length)
    allowed = structure.expand(batch, 1, length, length)
    if valid is not None:
        allowed = allowed & valid[:, None, None, :]
    return allowed | diagonal


def _check_cache_components(
    network: nn.Module, parameterization: object, state: DiffusionState
) -> None:
    """Refuse a cached call for parts whose computation is not declared to be
    per position, or whose inputs the cache cannot cut (see
    :meth:`DiffusionLanguageModel.predict`)."""
    declaration, why = _effective_capabilities(network, "forward")
    if not (isinstance(declaration, tuple) and "prefix_cache" in declaration):
        raise IncompatibleComponentsError(
            f"a cached prediction needs a network with prefix_cache, but "
            f"{type(network).__name__} does not declare it in its capabilities. "
            f"{why}".rstrip()
        )
    if "positionwise" not in declared_guarantees(parameterization):
        _, why = _positionwise_holds(parameterization)
        raise IncompatibleComponentsError(
            "a cached prediction passes the parameterization only the positions "
            "after the cache, so it needs a parameterization that guarantees "
            f"positionwise, but {type(parameterization).__name__} does not. {why}"
        )
    if getattr(network, "state_inputs", {}):
        raise IncompatibleComponentsError(
            f"{type(network).__name__} reads further state fields (state_inputs), "
            "which a cached prediction cannot cut to the positions after the "
            "cache (nothing declares which of them are per position)"
        )
    if type(state) is not DiffusionState:
        raise IncompatibleComponentsError(
            f"a cached prediction takes a DiffusionState, not the subclass "
            f"{type(state).__name__}, whose further fields it cannot cut to the "
            "positions after the cache"
        )


def _allowed(state: DiffusionState) -> Tensor:
    """The ``[B, 1, L, L]`` boolean mask of a call on ``state``: the
    structure as :func:`_structured_mask` makes it, or, without one, every
    valid key for every query."""
    batch, length = state.x.shape[0], state.x.shape[1]
    if state.attention_structure is not None:
        return _structured_mask(state.attention_structure, state.attention_mask, batch)
    if state.attention_mask is None:
        return torch.ones(1, 1, 1, 1, dtype=torch.bool, device=state.x.device).expand(
            batch, 1, length, length
        )
    valid = state.attention_mask.bool()
    return valid[:, None, None, :].expand(batch, 1, length, length)


def _check_boundary(allowed: Tensor, start: int, what: str) -> None:
    """Refuse a mask in which a row before ``start`` sees a column from
    ``start`` on."""
    region = allowed[..., :start, start:]
    if region.numel() and bool(region.any()):
        _, _, row, column = (int(v) for v in region.nonzero()[0])
        raise ValueError(
            f"row {row} of the attention structure sees column {start + column}, "
            f"but {what} ends before position {start}: positions written to the "
            "cache must not see later positions, whose keys and values would "
            "change. With a block-causal structure, the boundary is the start of "
            "a block"
        )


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
    the network's ``embedding_dim`` equals the representation's, and the
    network's ``vocab_size`` equals the representation's (a network that
    reads continuous states and returns logits over the representation's
    tokens); last,
    the network and the objective read and build the same ``state_type``
    (when either has one); that the network's ``state_inputs`` maps no field
    to an argument the model fills itself (``input_ids``, ``latents``,
    ``timestep``, ``attention_mask``, ``position_ids``); that the process's
    class-level ``capabilities`` declaration, when it has one that holds, is
    a tuple of names of :data:`dlmkit.protocols.PROCESS_CAPABILITIES`,
    whatever the objective requires; last, the capabilities the objective
    requires of the network and the process
    (:func:`dlmkit.protocols.check_capabilities`).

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
    representation_vocab = getattr(representation, "vocab_size", None)
    if (
        vocab_size is not None
        and representation_vocab is not None
        and vocab_size != representation_vocab
    ):
        raise IncompatibleComponentsError(
            f"{network_name} has vocab_size {vocab_size} but "
            f"{type(representation).__name__} has vocab_size "
            f"{representation_vocab}; they must be equal"
        )
    network_state = getattr(network, "state_type", DiffusionState)
    objective_state = getattr(objective, "state_type", DiffusionState)
    if network_state is not objective_state:
        raise IncompatibleComponentsError(
            f"{network_name} reads {network_state.__name__} but "
            f"{type(objective).__name__} builds {objective_state.__name__}; they "
            "must be the same class"
        )
    _check_state_inputs(network)
    # Whatever the objective requires: a process that declares an unknown or
    # malformed capability would otherwise pass or fail by the objective.
    _declared(process, "corrupt", PROCESS_CAPABILITIES, "process")
    check_capabilities(objective, network=network, process=process)


class DiffusionLanguageModel(OwnNamesOnSave):
    """A diffusion language model composed of a process, a network, a
    parameterization, an objective and an optional representation, as one
    ``PreTrainedModel`` with one configuration (:class:`DiffusionLanguageModelConfig`).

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
      ``timestep`` it returns the prediction for a noisy state instead.
    - ``swap(objective=...)`` replaces a component in one line and writes it
      to the configuration, so that ``save_pretrained`` saves it.
    - ``save_pretrained`` writes the model's own parameter names, also after
      loading a checkpoint under other names with ``key_mapping`` (as
      reading a publisher's checkpoint does).

    The components are read-only attributes: assign them with :meth:`swap`.
    """

    config_class = DiffusionLanguageModelConfig
    config: DiffusionLanguageModelConfig
    main_input_name = "input_ids"
    # As transformers' composite models declare them (EncoderDecoderModel):
    # the support is left to the nested models. transformers enables gradient
    # checkpointing on the checkpointed layers of every nested model (and
    # refuses it when none has any), and sets a plain attention
    # implementation on every nested model, which refuses one it cannot run.
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    # transformers' Trainer passes `num_items_in_batch` to a forward that takes
    # **kwargs when the batch has labels; the extra keywords of this forward
    # are the fields of a prediction's state. Without it, Trainer divides each
    # micro-batch's loss (the mean over that batch's target tokens) by the
    # number of accumulation steps: it averages the batch means.
    accepts_loss_kwargs = False

    network: PreTrainedModel
    representation: PreTrainedModel | None
    checkpoint_origin: CheckpointOrigin | None = None
    """Where a publisher's checkpoint read by :meth:`from_pretrained` came
    from (:class:`~dlmkit.models.CheckpointOrigin`); None for a model built or
    read from a DLMKit checkpoint. Not saved."""
    process: GenerativeProcess
    parameterization: Parameterization
    objective: Objective

    def __init__(self, config: DiffusionLanguageModelConfig) -> None:
        super().__init__(config)
        if config.network is None:
            raise ValueError("DiffusionLanguageModelConfig has no network")
        missing = [name for name in COMPONENTS if getattr(config, name) is None]
        if missing:
            raise ValueError(
                f"DiffusionLanguageModelConfig has no {', '.join(missing)}"
            )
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
        kind = _KINDS[name]
        # The position in the configuration gives the kind: the objective
        # "elf" and the sampler "elf" are different components.
        component = (
            from_config(value, kind=kind) if isinstance(value, Mapping) else value
        )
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
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Any = None,
        *args: Any,
        preset: "str | Callable[..., DiffusionLanguageModelConfig] | None" = None,
        **kwargs: Any,
    ) -> Any:
        """``PreTrainedModel.from_pretrained`` for DLMKit checkpoints and for the
        publishers' checkpoints of the ported families; then each part that
        references pretrained weights reads them, and frozen parts are frozen
        again.

        Anything that is not a publisher's checkpoint is read exactly as
        transformers reads it. The ``config.json`` is read as JSON
        (``auto_map`` is never followed and no publisher code runs), at the
        commit the revision resolves to (``huggingface_hub.resolve_revision``;
        that commit is passed on, so the configuration and the weights come
        from it; when it cannot be resolved, nothing is read here and
        transformers reads the checkpoint as it would without DLMKit; if that
        fails, its error carries a note saying that DLMKit could not resolve
        the revision and naming the resolution error (its type and message);
        the resolution error is also set as the cause when transformers'
        exception has none):

        - ``model_type`` ``"dlmkit_diffusion_language_model"`` (a model saved
          with ``save_pretrained``) or, for a subclass, the ``model_type`` of
          its ``config_class``, a ``config.json`` without ``model_type``,
          a PEFT adapter directory, an explicit adapter selection
          (a non-empty ``adapter_kwargs``, not inspected at all), or a
          ``config`` given for a checkpoint of no published format:
          transformers' own loading,
          unchanged. A publisher's checkpoint as an adapter's base model is not
          supported.
        - A publisher's checkpoint, of the format a ``preset`` name belongs to
          (whatever its ``model_type`` and ``architectures``: a fine-tune
          whose metadata changed is read this way; the one exception is a
          checkpoint whose ``model_type`` is DLMKit's own, which holds its
          method and for which ``preset`` raises ``TypeError``), or else of the
          format whose
          ``model_type`` and ``architectures`` it has
          (``dlmkit.models._PUBLISHED_FORMATS``: LLaDA, Dream and DiffuCoder,
          Nemotron-Labs-Diffusion): the publisher's configuration becomes the
          port's network configuration (options the port does not implement
          are refused), a preset gives the method around it, and the
          safetensors are read with the format's ``key_mapping``. A missing or
          unexpected tensor raises ``ValueError`` (transformers alone
          initialises missing weights at random with a warning); transformers
          itself refuses a misshapen one.
        - Any other ``model_type``, with no ``config`` given: ``ValueError``
          naming what was found and the formats that can be read.

        The method of a publisher's checkpoint is, in this order of
        precedence: ``config`` (a ``DiffusionLanguageModelConfig``, or a path or
        identifier read as one, as transformers takes it), ``preset`` (a
        preset's name, such as ``"diffucoder"``, or a function called with a
        copy of the network configuration as ``network=`` that returns a
        ``DiffusionLanguageModelConfig`` around that network unchanged: a
        preset decides the method, not the network),
        the preset of a known repository (the repository passed is one of the
        format's known checkpoints, at any revision), or the format's default
        preset. For a publisher's checkpoint without ``config`` (or with a
        configuration object), DLMKit passes a configuration object (built
        from the preset, or the caller's), so the remaining keyword arguments
        are treated as transformers treats them alongside a configuration
        object: they go to the model's constructor, which refuses unknown
        ones. A ``config`` path is passed to transformers as it is. To change
        configuration attributes, pass ``config`` or set them after
        loading. A publisher's
        files describe only the network, so the default is a guess, which is
        recorded. ``model.checkpoint_origin`` (also
        ``loading_info["checkpoint_origin"]``) is a
        :class:`~dlmkit.models.CheckpointOrigin`: the format, the source, the
        commit read, the ``subfolder`` and ``variant``, the known checkpoint
        whose files were read (its Hub repository at its pinned revision, from
        the repository's root safetensors without a variant; never a local
        directory), whether those files are verified (the known checkpoint is
        output-validated: compared with the publisher's and meeting the
        comparison's criterion) and how the method was
        chosen. It is None for
        anything else, and it is not saved by ``save_pretrained``. One INFO
        line is logged (logger ``"dlmkit.models"``) when the files are not
        verified or the method is the format's default. Without ``revision``
        the latest files are read, as transformers does; the known
        repositories, their pinned revisions and whether they are
        output-validated are listed in ``docs/models/loading.md``.

        transformers builds the nested models with their ``__init__``, not
        their ``from_pretrained``, and loading resets ``requires_grad``; both
        are completed here (``load_referenced_weights`` of the network and the
        representation, when they have it, with the keys the checkpoint
        lacked). ``cache_dir``, ``token``, ``local_files_only`` and ``proxies``
        are passed on to that reading; ``revision`` is not (it names the
        revision of this checkpoint, and a referenced part has its own). With
        ``output_loading_info=True`` the result is ``(model, loading_info)``,
        as transformers returns it.

        With a ``device_map``, accelerate attaches a hook to every child
        module that moves the module's inputs to its device. The components
        (``process``, ``parameterization``, ``objective``) receive the model
        itself as an input, which cannot be moved while parts are offloaded.
        The hooks of a component that holds no parameter and no buffer (at
        any depth; every built-in one) have nothing to place and are removed.
        A user's component that holds tensors keeps its hooks, so that its
        tensors are placed; such an objective, which receives the model, does
        not run while parts of the model are offloaded.

        Raises:
            TypeError: If both ``config`` and ``preset`` are given, ``preset``
                is given for a DLMKit checkpoint, a PEFT adapter or with a
                non-empty ``adapter_kwargs``,
                ``key_mapping`` for a publisher's checkpoint (the format sets
                it), or a preset function returns something else than a
                ``DiffusionLanguageModelConfig``.
            ValueError: If the ``config.json`` is of no format DLMKit reads (and
                no ``config`` is given), is claimed by two formats (``preset``
                chooses), no format has the preset, a preset function changes
                the network, an option of the publisher's configuration is not
                implemented, or the tensors do not fit.
        """
        from dlmkit.models._published import (
            Unresolved,
            check_loading_info,
            log_origin,
            plan,
        )

        if preset is not None and kwargs.get("config") is not None:
            raise TypeError("give config or preset, not both")
        load = None
        if pretrained_model_name_or_path is not None:
            # A subclass reads its configuration with its own config_class,
            # as transformers does, so that model_type is a DLMKit checkpoint
            # too.
            # A tuple: membership by equality, so that a model_type that is not
            # a string (a list, an object) is simply of no format.
            own: tuple[str, ...] = (DiffusionLanguageModelConfig.model_type,)
            if cls.config_class is not None:
                own += (cls.config_class.model_type,)
            load = plan(pretrained_model_name_or_path, kwargs, preset, own)
        elif preset is not None:
            raise TypeError("preset needs a checkpoint to read")
        if isinstance(load, Unresolved):
            unresolved, load = load, None
        else:
            unresolved = None
        options = dict(kwargs) if load is None else load.options
        try:
            model, info = load_with_info(
                super().from_pretrained, (pretrained_model_name_or_path, *args), options
            )
        except Exception as error:
            if unresolved is not None:
                error.add_note(
                    f"DLMKit could not resolve the revision of {unresolved.source} "
                    f"({type(unresolved.error).__name__}: {unresolved.error}), so it "
                    "could not inspect whether it is a publisher's checkpoint; "
                    "transformers read it as it would without DLMKit"
                )
                if error.__cause__ is None:
                    error.__cause__ = unresolved.error
            raise
        if load is not None:
            check_loading_info(
                load.origin.source, load.format.name, info, load.format.ignored_keys
            )
        model._load_references(info["missing_keys"], hub_options(kwargs))
        model._remove_component_hooks()
        origin = None if load is None else load.origin
        model.checkpoint_origin = origin
        info["checkpoint_origin"] = origin
        if origin is not None:
            log_origin(origin)
        return (model, info) if kwargs.get("output_loading_info") else model

    def _remove_component_hooks(self) -> None:
        hooked = [
            module
            for module in (getattr(self, name) for name in COMPONENTS)
            if hasattr(module, "_hf_hook")
            # A component that holds tensors keeps the hooks that place them.
            and next(module.parameters(), None) is None
            and next(module.buffers(), None) is None
        ]
        if hooked:
            # Only a model dispatched by accelerate has hooks.
            hooks = import_optional("accelerate.hooks")
            for module in hooked:
                hooks.remove_hook_from_module(module, recurse=True)

    def _load_references(
        self, missing_keys: Collection[str], options: dict[str, Any]
    ) -> None:
        for name in ("network", "representation"):
            load = getattr(getattr(self, name), "load_referenced_weights", None)
            if callable(load):
                prefix = name + "."
                missing = [
                    key.removeprefix(prefix)
                    for key in missing_keys
                    if key.startswith(prefix)
                ]
                load(missing_keys=missing, **options)

    def load_referenced_weights(self, **kwargs: Any) -> None:
        """Read the weights of the parts referenced by source and revision (the
        frozen encoder of ELF) and freeze the frozen parts again.

        ``from_pretrained`` does this; call it after building a model from a
        configuration whose parts reference pretrained weights, which
        building alone never downloads (until then, ELF's representation
        refuses to encode).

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

    def get_output_embeddings(self) -> nn.Module | None:
        return self.network.get_output_embeddings()

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused: the network's vocabulary, the process's ``vocab_size`` and
        its mask token change together
        (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def save_pretrained(self, *args: Any, **kwargs: Any) -> Any:
        """Save as ``PreTrainedModel.save_pretrained`` does, with
        ``save_original_format`` False by default, after checking
        that every component can be written to a configuration.

        Each component is written with :func:`dlmkit.registry.to_config`,
        which reaches the registered components nested in its arguments, and
        whose result is not used. If any component cannot be written, for
        example because its class has been redefined since (its name now
        builds the new class) or because an argument holds a value that is
        neither a JSON value nor a registered component, it raises and
        nothing is written. No component is built and no random number is
        drawn. What is saved is the configuration recorded when the model was
        assembled or a component last swapped in; the check does not compare
        the live components with it, so an attribute of a component changed
        afterwards is not saved (replace components with :meth:`swap`).

        Raises:
            dlmkit.registry.ComponentConfigError: If a component cannot be
                written to a configuration.
        """
        for name in COMPONENTS:
            to_config(getattr(self, name))
        return super().save_pretrained(*args, **kwargs)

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

    def predict(
        self,
        state: DiffusionState,
        *,
        cache: DynamicCache | None = None,
        commit_until: int | None = None,
    ) -> Prediction:
        """The prediction for ``state``: the parameterization applied to the
        network's raw output.

        The network is called with the state (``input_ids`` or ``latents``),
        its time input (``state.t``, or with ``time_input = "total_noise"`` the
        total noise of the process at ``state.t``, computed in float64 and
        rounded to float32), the validity mask, and the fields of the state
        that it reads (``state_inputs``). The parameterization receives the
        state itself. Every field that the parameterization lists in
        ``provides`` is filled.

        The optional layout of the state reaches the network only when the
        state has it, and only a network that declares it in
        ``capabilities``:

        - ``state.attention_structure``: the network's ``attention_mask`` is
          then the ``[B, 1, L, L]`` boolean mask ``structure & valid_key``
          (``valid_key`` from ``state.attention_mask``, when there is one),
          in which every query may also attend to its own key, so that no
          row is empty (the output at an invalid position stays
          unspecified). Without padding and with a structure that already
          allows the diagonal, it is a view of the structure.
        - ``state.position_ids``: passed as ``position_ids``, ``[B, L]``.
        - ``state.self_condition``: passed as ``self_condition``, as it is
          (``"self_condition"``).
        - ``state.target_time``: passed as ``target_time``
          (``"target_time"``), in the form in which a time reaches the
          network (below), by its own kind. It is refused with
          ``time_input = "total_noise"``, for which no conversion of a target
          time is defined.
        - ``state.clean_tokens``: passed as ``clean_tokens``
          (``"clean_tokens"``), as it is.
        - ``state.log_snr``: passed as ``log_snr`` (``"log_snr"``), in the
          form in which a time reaches the network (below), by its own kind.
          Neither field is cast: a float64 ``log_snr`` reaches the network
          as float64, as a continuous ``x`` reaches it in its own dtype.
          Both are refused with ``time_input = "total_noise"``: their
          meaning depends on whether a position's time is 0 or positive,
          which the total noise rounded to float32 need not keep.
        - A time per position (``state.t`` ``[B, L]``): passed as
          ``timestep`` (or its total noise, of the same shape).

        A state without them gives the network exactly the call it had
        before these fields existed.

        With a ``cache`` (a transformers ``DynamicCache``), the call reuses
        the keys and values of a clean prefix. The state is the same as
        without it (all ``L`` positions, the square structure, the
        positions, the time); the cache holds the keys and values of the
        positions ``0 .. p - 1`` in every attention layer, ``p`` its length
        at the start of the call (``DynamicCache()`` for none). Only the
        positions ``p .. L - 1`` are computed, and the prediction holds only
        them (each field ``[B, L - p, ...]``): in exact arithmetic it is the
        uncached prediction of those positions, when the network declares
        ``"prefix_cache"``, the parameterization guarantees
        ``"positionwise"``, and the caller keeps the contract below. In
        floating point the two are computed with matrices of other shapes,
        so they agree within rounding, not bit for bit. ``commit_until = c``
        (``p <= c <= L``) also keeps the keys and values of the positions
        ``p .. c - 1`` in the cache; without it the call only reads it.
        Afterwards every layer holds ``c`` positions (``p`` without
        ``commit_until``): what the call appended after them is cut with
        ``crop`` (called only with a negative count of at least 1). A
        ``self_condition`` (for a network that declares ``"self_condition"``)
        reaches the network as ``self_condition[:, p:]``; without one the
        keyword is not passed, as without a cache. The parameterization's
        state of those positions does not carry it: a parameterization that
        guarantees ``"positionwise"`` does not read ``self_condition``
        (without a cache it receives the whole state, field included). A
        ``target_time`` (for a network that declares ``"target_time"``)
        reaches the network as ``target_time[:, p:]`` when it is per
        position and as it is otherwise; without one the keyword is not
        passed. The parameterization's state does not carry it either. The
        same holds for ``log_snr`` (``"log_snr"``), and ``clean_tokens``
        (``"clean_tokens"``) reaches the network as ``clean_tokens[:, p:]``.

        Checked on every cached call: that the network declares
        ``"prefix_cache"`` and the parameterization ``"positionwise"`` (read
        as the capabilities are: a subclass that overrides ``forward`` must
        declare it again), that the network has no ``state_inputs`` and that
        the state is a ``DiffusionState`` itself (``IncompatibleComponentsError``);
        that every layer of the cache is of a class the network declares in
        ``cache_layer_types`` (by default only ``DynamicLayer``; ``TypeError``
        if the cache is not a ``DynamicCache``), that all layers hold the same
        number of positions (a layer that is not initialised holds none) and
        were written for the state's batch size, that the state has
        ``position_ids``, that ``p < L`` and ``p <= c <= L``, and that in the
        mask the network would get (the structure with the padding and the
        diagonal, or every valid key without a structure) no row before
        ``p`` sees a column from ``p`` on and no row before ``c`` sees a
        column from ``c`` on (``ValueError``, naming a row and a column).
        Without a structure every position sees every other, so ``p`` must
        be 0 and ``c`` 0 or ``L``. The network checks that the cache has one
        layer per attention layer when ``p > 0``. After the network and the
        parameterization, a call that commits (``c > p``) checks that the
        cache has at least one layer and that every layer holds at least
        ``c`` positions (``ValueError``): it verifies only that the positions
        it commits were written, not the network's declaration. A call with
        ``c = p`` checks nothing.

        If the call raises (in any layer, in the parameterization, in the
        check of the committed positions, while cutting the layers back to
        ``c`` after them, or a
        ``KeyboardInterrupt``), every layer that existed is cut back to its
        length at the start, so its length, keys and values are those it
        had; a layer the call created is left initialised with no positions
        (and the batch size it was written with). If the cut itself fails,
        a note is added to the error: the cache must then be discarded.
        transformers' ``DynamicSlidingWindowLayer`` (which only the
        DiffusionGemma network takes) refuses the cut once it reports
        ``sliding_window`` positions or more: a call that fails after
        writing that far, or that commits fewer positions than it wrote
        (``commit_until=None`` included), then raises with that note.

        The caller's contract, which is not checked:

        - After writing the cache, do not change the prefix's tokens,
          positions, validity, the structure's ``[0:p, 0:p]`` part or (for a
          network that reads it) its time; never rewrite a cached position.
          A change of structure or validity inside the prefix is not
          detected.
        - Show every cached position to every later call with the
          self-conditioning input it was written with: in the call that
          wrote it and in the later one, either ``state.self_condition`` is
          ``None`` in both, or it is a tensor in both whose values at that
          position (all of them, in every row) are equal in shape, dtype and
          value. A position's self-conditioning enters its keys and values,
          which later positions read. So once at least one position is
          cached, do not switch ``self_condition`` between ``None`` and a
          tensor; before anything is written (an empty cache) the rule
          does not restrict it. The rule is sufficient, not necessary: a
          network may ignore the input at some positions, but that is its
          own property, and ``None`` and a tensor of zeros need not be the
          same input. Breaking the rule is not detected, and it can make
          the cached prediction differ from the uncached one.
        - The same holds for ``state.target_time``, but only at the cached
          positions whose time is positive: a network that declares
          ``"target_time"`` depends on nothing of the field at the positions
          of time 0. Only the cached positions whose time is 0 (a clean
          prefix) may be written with ``target_time=None`` and read with any
          values there; nothing requires a committed position to have time
          0, and one of positive time keeps the rule above.
        - The same holds for ``state.log_snr``, at the cached positions whose
          time is positive, by the value that stands at the position (a
          single value, or one per row, spread to it), in dtype and value,
          whatever the form it is given in. And for ``state.clean_tokens``,
          but at the cached positions whose time is 0: a declaring network
          depends on nothing of the field at the positions of positive
          time, so only those positions may be written with
          ``clean_tokens=None`` and read with any ids there.
        - A cache is bound to the batch (the rows) it was first written
          with; use a new cache for another batch.
        - While the cache lives, do not change the weights, buffers,
          adapters (enabling, disabling, switching, merging), hooks, the
          configuration, the training mode, the dtype or the autocast state,
          and do not take gradients (the built-in samplers run in evaluation
          mode without gradients).
        - Do not write into the cache directly, and do not share one cache
          between calls that run at the same time.
        - A network declares ``"prefix_cache"`` and a parameterization
          ``"positionwise"`` only when their computation is per position as
          :data:`dlmkit.protocols.NETWORK_CAPABILITIES` and
          :func:`dlmkit.protocols.declared_guarantees` say; a wrong
          declaration is not detected.

        Raises:
            TypeError: If the state is not of the class the network reads, or
                its time is not a tensor.
            ValueError: If the total noise is not finite at a time of
                ``state.t``.
            IncompatibleComponentsError: If the parameterization returned a
                prediction without a field it declares, the state has a
                structure, position ids, a self-conditioning input, a target
                time, clean tokens, a log-SNR or a time per position that the
                network does not declare (an objective or sampler that builds
                such states declares ``requires_network``, and is refused
                when the model is assembled or sampling starts), or a target
                time, clean tokens or a log-SNR with ``time_input =
                "total_noise"``; with a cache, as listed above.
            ValueError: With a cache, as listed above; and ``commit_until``
                without a cache.
            TypeError: If ``cache`` is not a ``DynamicCache``.
        """
        network = self.network
        state_type = getattr(network, "state_type", DiffusionState)
        if not isinstance(state, state_type):
            raise TypeError(
                f"{type(network).__name__} reads {state_type.__name__}, got "
                f"{type(state).__name__}"
            )
        # Also here, not only when the state is built: a subclass whose
        # __post_init__ does not call the base's skips the check there, and a
        # field assigned after the state was built was never checked. A time
        # that is not a tensor is refused here, before anything is computed.
        _check_layout(state)
        _check_state_inputs(network)
        _check_layout_capabilities(network, state)
        if state.target_time is not None and self.config.time_input == "total_noise":
            raise IncompatibleComponentsError(
                "the state has a target_time, but the model gives its network the "
                'total noise as the time input (time_input = "total_noise"), and '
                "no conversion of a target time to the total noise is defined; "
                'use time_input = "t" or a state without target_time'
            )
        carried = [
            name
            for name in ("clean_tokens", "log_snr")
            if getattr(state, name) is not None
        ]
        if carried and self.config.time_input == "total_noise":
            raise IncompatibleComponentsError(
                f"the state has {' and '.join(carried)}, whose meaning depends on "
                "whether a position's time is 0 or positive, but the model gives "
                "its network the total noise rounded to float32 as the time input "
                '(time_input = "total_noise"), which need not keep a small '
                'positive time apart from 0; use time_input = "t" or a state '
                "without them"
            )
        if cache is None and commit_until is not None:
            raise ValueError("commit_until needs a cache")
        if cache is not None:
            _check_cache_components(network, self.parameterization, state)
        # A 0-dimensional or [1] time and one per position reach the network
        # as given (the call they always had); a single time of higher rank
        # as [1]; one per row with singleton dimensions ([B, 1]) as [B]. The
        # target time and the log-SNR in the same way, each by its own kind.
        kind, time = _network_time("t", state.t, state)
        times = {
            name: _network_time(name, value, state)
            for name in ("target_time", "log_snr")
            if (value := getattr(state, name)) is not None
        }
        if self.config.time_input == "total_noise":
            value, rounded = _total_noise(self.process, time)
            bad = ~(torch.isfinite(value) & torch.isfinite(rounded))
            if bool(bad.any()):
                i = tuple(bad.nonzero()[0].tolist())
                raise ValueError(
                    f"the total noise is not finite at t[{', '.join(map(str, i))}] "
                    f"= {time[i].item()}"
                )
            time = rounded
        if cache is not None:
            return self._predict_cached(state, time, kind, times, cache, commit_until)
        inputs: dict[str, Any] = {
            "timestep": time,
            "attention_mask": state.attention_mask,
        }
        if state.attention_structure is not None:
            inputs["attention_mask"] = _structured_mask(
                state.attention_structure, state.attention_mask, state.x.shape[0]
            )
        if state.position_ids is not None:
            inputs["position_ids"] = state.position_ids.expand(
                state.x.shape[0], state.x.shape[1]
            )
        if state.self_condition is not None:
            inputs["self_condition"] = state.self_condition
        for name, (_, value) in times.items():
            inputs[name] = value
        if state.clean_tokens is not None:
            inputs["clean_tokens"] = state.clean_tokens
        if getattr(network, "reads_tokens", True):
            inputs["input_ids"] = state.x
        else:
            inputs["latents"] = state.x
        for argument, field in getattr(network, "state_inputs", {}).items():
            inputs[argument] = getattr(state, field)
        raw = network(**inputs).logits
        prediction = self.parameterization(raw, state, process=self.process)
        for field in self.parameterization.provides:
            if not prediction.has(field):
                raise IncompatibleComponentsError(
                    f"{type(self.parameterization).__name__} declares {field} in "
                    "`provides` but returned a prediction without it"
                )
        return prediction

    def _predict_cached(
        self,
        state: DiffusionState,
        time: Tensor,
        kind: str,
        times: dict[str, tuple[str, Tensor]],
        cache: DynamicCache,
        commit_until: int | None,
    ) -> Prediction:
        """The cached call of :meth:`predict`, after the checks of the state
        and the components; ``time`` is the network's time input for the
        whole state, of the kind ``kind``, and ``times`` the kind and the
        network's form of the target time and the log-SNR, by name (only
        those the state has)."""
        batch, length = state.x.shape[0], state.x.shape[1]
        start = check_cache(
            cache,
            batch,
            getattr(self.network, "cache_layer_types", (DynamicLayer,)),
        )
        if state.position_ids is None:
            raise ValueError(
                "a cached prediction needs the state's position_ids: the "
                "network's default positions count from the start of its input, "
                "which is no longer position 0"
            )
        if start >= length:
            raise ValueError(
                f"the cache holds {start} positions and the state has {length}: "
                "there is nothing to predict after the cache"
            )
        end = start if commit_until is None else operator.index(commit_until)
        if not start <= end <= length:
            raise ValueError(
                f"commit_until must be between the cache's length {start} and the "
                f"state's length {length}, got {end}"
            )
        allowed = _allowed(state)
        _check_boundary(allowed, start, "the cache")
        if end != start:
            _check_boundary(allowed, end, "commit_until")
        network = self.network
        inputs: dict[str, Any] = {
            "timestep": time[:, start:] if kind == PER_POSITION else time,
            "attention_mask": allowed[:, :, start:, :],
            "position_ids": state.position_ids.expand(batch, length)[:, start:],
            "cache": cache,
        }
        if state.self_condition is not None:
            inputs["self_condition"] = state.self_condition[:, start:]
        for name, (value_kind, value) in times.items():
            inputs[name] = value[:, start:] if value_kind == PER_POSITION else value
        if state.clean_tokens is not None:
            inputs["clean_tokens"] = state.clean_tokens[:, start:]
        x = state.x[:, start:]
        inputs["input_ids" if getattr(network, "reads_tokens", True) else "latents"] = x
        part = DiffusionState(
            x=x,
            t=state.t[:, start:] if kind == PER_POSITION else state.t,
            attention_mask=(
                None
                if state.attention_mask is None
                else state.attention_mask[:, start:]
            ),
        )
        lengths = layer_lengths(cache)
        try:
            raw = network(**inputs).logits
            prediction = self.parameterization(raw, part, process=self.process)
            for field in self.parameterization.provides:
                if not prediction.has(field):
                    raise IncompatibleComponentsError(
                        f"{type(self.parameterization).__name__} declares {field} "
                        "in `provides` but returned a prediction without it"
                    )
            # Inside the handler: a commit of positions the network did not
            # write, and a cut that fails part way (or is interrupted), are
            # undone like any other failure of the call.
            check_committed(cache, start, end)
            restore(cache, [end] * len(cache.layers))
        except BaseException as error:
            try:
                restore(cache, lengths)
            except BaseException:
                # A fixed text: formatting the cut's own error could raise
                # and replace the original one.
                error.add_note(
                    "the cache could not be cut back to its length before the "
                    "call; discard it"
                )
            raise
        return prediction

    def generate(
        self,
        *,
        sampler: "Sampler | StepSampler | None" = None,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> "SamplerOutput":
        """Generate with ``sampler``, or with the model's default sampler.

        Only a shortcut: it calls ``sampler.sample(self, ...)`` with the
        other arguments as given, and returns its output unchanged. Without
        ``sampler`` the sampler is ``dlmkit.samplers.default_sampler(self)``,
        built from ``config.sampler``. The sampler checks the arguments and
        the model, draws every random number from ``generator`` and restores
        the training modes, exactly as when it is called directly; the
        sampling itself stays outside the model.

        The arguments are those of :meth:`dlmkit.samplers.Sampler.sample`
        (keywords only), not those of transformers' ``GenerationMixin.generate``:
        ``max_new_tokens``, ``do_sample`` and the like are not taken (Python
        raises ``TypeError``). The length is ``seq_len``, the full length of
        each sequence prompt included.

        Args:
            sampler: The sampler to use: a ``Sampler``, or anything with its
                ``sample`` call (``StepSampler``); ``None`` builds the default
                sampler anew on each call. A configuration or a registered
                name is not taken: build the sampler with
                ``Sampler.from_config``.
            batch_size: Passed to ``sampler.sample``.
            seq_len: Passed to ``sampler.sample``.
            prompt_ids: Passed to ``sampler.sample``.
            prompt_mask: Passed to ``sampler.sample``.
            attention_mask: Passed to ``sampler.sample``.
            generator: Passed to ``sampler.sample``.
            device: Passed to ``sampler.sample``.

        Returns:
            The sampler's output (:class:`dlmkit.samplers.SamplerOutput`).

        Raises:
            TypeError: If ``sampler`` has no callable ``sample`` (a
                configuration or a name, for example), before anything else.
            ValueError: If ``sampler`` is None and the configuration names no
                sampler; and whatever the sampler raises for its arguments.
            dlmkit.registry.ComponentConfigError: If the configuration's
                sampler cannot be built.
            IncompatibleComponentsError: If the sampler cannot sample this
                model.
        """
        if sampler is not None and not callable(getattr(sampler, "sample", None)):
            raise TypeError(
                "sampler must be a sampler object (with a sample method), got "
                f"{type(sampler).__name__}; build one from a configuration with "
                "dlmkit.samplers.Sampler.from_config(config)"
            )
        # Imported here, so that the model module does not depend on the
        # samplers at import time (the samplers depend on the model's parts).
        from dlmkit.samplers.base import default_sampler

        if sampler is None:
            sampler = default_sampler(self)
        return sampler.sample(
            self,
            batch_size=batch_size,
            seq_len=seq_len,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            attention_mask=attention_mask,
            generator=generator,
            device=device,
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        labels: Tensor | None = None,
        generator: torch.Generator | None = None,
        timestep: Tensor | None = None,
        latents: Tensor | None = None,
        return_dict: bool | None = None,
        **state_fields: Tensor,
    ) -> DiffusionLanguageModelOutput | tuple[Tensor | dict[str, Tensor], ...]:
        """The loss on clean sequences, or the prediction for a noisy state.

        Training (no ``timestep``). Three kinds of position:

        - padding (``attention_mask`` False): not attended to, not noised,
          not scored;
        - context (``labels`` of ``-100``, transformers' ignored label, at a
          valid position): kept clean (never noised), attended to, not
          scored; its token is read from ``input_ids``. This is the shape of
          prompt-completion training: the prompt in ``input_ids`` with labels
          of ``-100``;
        - target (every other valid position): noised and scored, its clean
          token read from ``labels`` (or ``input_ids`` without labels).

        The objective receives the context as a ``target_mask`` and
        normalises the loss and the metrics per target token of this batch:
        the loss is the mean over the batch's target tokens. Gradient
        accumulation and distributed training (``Trainer``, Lightning, DDP)
        average these batch means, each batch with the same weight; that is
        not one mean over all the target tokens of an optimizer step when the
        batches hold different numbers of target tokens. Only the
        objectives of masked (absorbing) diffusion keep a context clean (MDLM,
        D3PM, score entropy); the others raise ``ValueError`` for a batch with
        context positions. A batch without ``-100`` at a valid position passes
        no target mask, exactly as without labels.

        The objective draws its times and noise from ``generator``; ``None``
        draws them from torch's default generator of the device (so
        ``transformers.set_seed``, or the ``seed`` of ``Trainer``, makes a run
        reproducible; every process of a distributed run then draws the same
        numbers unless it is seeded differently). Dropout always draws from
        the default generator.

        Extra keywords in training (any keyword this method does not name,
        such as a class label) are model-specific inputs, as in transformers:
        each is passed by keyword to the objective's ``forward``, which must
        name it as a parameter that can be passed by keyword. The names the
        model fills itself (the objective's first three positional
        parameters, ``generator`` and ``target_mask``) do not count, nor does
        a ``**kwargs`` parameter. Any other keyword raises ``TypeError``,
        naming the objective and the keywords it takes. ``Trainer`` passes
        such a batch key only when it keeps the column: it drops the columns
        that this signature does not name except ``label``, ``label_ids`` and
        ``TrainingArguments.label_names``, unless
        ``TrainingArguments(remove_unused_columns=False)``.

        Prediction (``timestep`` given): the state ``input_ids`` (tokens) or
        ``latents`` (continuous) at ``timestep`` (a tensor, read as the
        state's time ``t``), with the extra fields of the
        state the network reads as keywords (ELF: ``decode``,
        ``self_condition``, ``guidance_scale``); returns the prediction's
        fields. ``labels`` and ``generator`` belong to training and are
        refused here, so a batch from
        :class:`~dlmkit.data.DiffusionLanguageModelCollator` (which always
        holds ``labels``) is not unpacked into a prediction call: pass
        ``input_ids`` or ``latents``, ``timestep``, an optional
        ``attention_mask`` and the state fields the network reads.

        ``return_dict=False`` (or ``config.return_dict`` False, when
        ``return_dict`` is not given) returns the output's fields that are
        not ``None`` as a tuple, in the order of
        :class:`DiffusionLanguageModelOutput`, as transformers' models do.

        Raises:
            ValueError: If both ``input_ids`` and ``latents`` are given, the
                inputs of the chosen mode are missing or of another shape,
                ``labels`` or ``generator`` come with ``timestep``, context
                positions have no ``input_ids``, or the objective cannot keep a
                context clean.
            TypeError: If an extra keyword in training is not one the
                objective takes, ``latents`` is given in training, or
                ``timestep`` is neither ``None`` (which selects training) nor
                a tensor.
        """
        output = self._forward(
            input_ids,
            attention_mask,
            labels,
            generator,
            timestep,
            latents,
            state_fields,
        )
        if return_dict is None:
            return_dict = self.config.return_dict
        return output if return_dict else output.to_tuple()

    def _forward(
        self,
        input_ids: Tensor | None,
        attention_mask: Tensor | None,
        labels: Tensor | None,
        generator: torch.Generator | None,
        timestep: Tensor | None,
        latents: Tensor | None,
        state_fields: dict[str, Tensor],
    ) -> DiffusionLanguageModelOutput:
        if input_ids is not None and latents is not None:
            raise ValueError("give input_ids or latents, not both")
        mask = bool_mask(attention_mask)
        if timestep is not None:
            given = [
                name
                for name, value in (("labels", labels), ("generator", generator))
                if value is not None
            ]
            if given:
                raise ValueError(
                    f"{' and '.join(given)} belong to training; a prediction "
                    "(with timestep) does not take them: pass input_ids or "
                    "latents, timestep, an optional attention_mask and the "
                    "state fields the network reads, without labels and "
                    "generator (a collated training batch holds labels)"
                )
            return self._prediction(input_ids, latents, timestep, mask, state_fields)
        if latents is not None:
            raise TypeError("latents is an input of a prediction (with timestep)")
        parameters = inspect.signature(self.objective.forward).parameters
        _check_objective_inputs(type(self.objective).__name__, parameters, state_fields)
        clean, target_mask = _targets(input_ids, labels, mask)
        if target_mask is None:
            # Without context positions, the call of an objective that predates
            # target masks.
            out = self.objective(self, clean, mask, generator=generator, **state_fields)
        else:
            if "target_mask" not in parameters:
                raise ValueError(
                    f"{type(self.objective).__name__} does not take a target_mask, "
                    "so it cannot train on a batch with context positions "
                    "(labels of -100 at valid positions)"
                )
            out = self.objective(
                self,
                clean,
                mask,
                generator=generator,
                target_mask=target_mask,
                **state_fields,
            )
        return DiffusionLanguageModelOutput(loss=out.loss, metrics=out.metrics)

    def _prediction(
        self,
        input_ids: Tensor | None,
        latents: Tensor | None,
        timestep: Tensor,
        mask: Tensor | None,
        state_fields: dict[str, Tensor],
    ) -> DiffusionLanguageModelOutput:
        network = self.network
        reads_tokens = getattr(network, "reads_tokens", True)
        x = input_ids if reads_tokens else latents
        if x is None:
            name = "input_ids" if reads_tokens else "latents"
            raise ValueError(f"{type(network).__name__} reads {name}; give it")
        state_type = getattr(network, "state_type", DiffusionState)
        state = state_type(x=x, t=timestep, attention_mask=mask, **state_fields)
        prediction = self.predict(state)
        return DiffusionLanguageModelOutput(
            log_probs=prediction.log_probs,
            x0=prediction.x0,
            log_score=prediction.log_score,
            logits=prediction.logits,
        )


_KEYWORD_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def _objective_inputs(parameters: Mapping[str, inspect.Parameter]) -> list[str]:
    """The names of the extra training inputs an objective's ``forward``
    takes, from its signature (without ``self``): the parameters that can be
    passed by keyword, except the three it receives positionally (the model,
    the clean tokens and the validity mask, whatever their names) and
    ``generator`` and ``target_mask``, which the model fills. A ``**kwargs``
    parameter names nothing."""
    positional = [
        name
        for name, parameter in parameters.items()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ][:3]
    filled = {*positional, "generator", "target_mask"}
    return [
        name
        for name, parameter in parameters.items()
        if parameter.kind in _KEYWORD_KINDS and name not in filled
    ]


def _check_objective_inputs(
    objective: str,
    parameters: Mapping[str, inspect.Parameter],
    given: Mapping[str, object],
) -> None:
    """Refuse the extra training keywords that the objective's ``forward``
    does not take (:func:`_objective_inputs`), naming the objective, the
    keywords and those it takes."""
    accepted = _objective_inputs(parameters)
    refused = sorted(name for name in given if name not in accepted)
    if not refused:
        return
    takes = f"takes: {', '.join(accepted)}" if accepted else "takes none"
    raise TypeError(
        f"{objective}.forward does not take {', '.join(map(repr, refused))}: in "
        "training, a keyword that the model's forward does not name goes to the "
        f"objective, and {objective}.forward {takes} (with timestep, a prediction "
        "reads such keywords as fields of the state the network reads)"
    )


def _targets(
    input_ids: Tensor | None, labels: Tensor | None, mask: Tensor | None
) -> tuple[Tensor, Tensor | None]:
    """The clean sequences and the target mask (``None`` when every valid
    position is a target) of a training batch."""
    if labels is None:
        if input_ids is None:
            raise ValueError("give the clean sequences as input_ids or labels")
        return input_ids, None
    if input_ids is not None and input_ids.shape != labels.shape:
        raise ValueError(
            f"labels {list(labels.shape)} and input_ids {list(input_ids.shape)} "
            "must have the same shape"
        )
    ignored = labels == IGNORE_INDEX
    if not bool(ignored.any()):
        return labels, None
    context = ignored if mask is None else ignored & mask
    filler = torch.zeros_like(labels) if input_ids is None else input_ids
    clean = torch.where(ignored, filler, labels)
    if not bool(context.any()):
        # -100 only at padding, which is neither attended to nor scored.
        return clean, None
    if input_ids is None:
        raise ValueError(
            "labels of -100 at valid positions mark context, whose tokens are "
            "read from input_ids; give input_ids"
        )
    return clean, ~ignored
