"""The prediction and the loss of a diffusion language model, as functions.

:class:`~dlmkit.models.DiffusionLanguageModel` calls them from ``predict``,
``_predict_cached``, ``forward`` and the prediction through ``forward``. The
prediction reads the network, the parameterization, the process and the time
input from a :class:`PredictionParts` at the points where it uses them, and
calls the network and the cached path through it, so that a caller can route
the network's call through a wrapper and keep its own dispatch.

:func:`check_parts` and :func:`check_network` check that the parts fit
together, and ``COMPONENTS`` and ``TIME_INPUTS`` name what a method is made of.
"""

import inspect
import math
import operator
from collections.abc import Mapping
from typing import Any, Protocol, cast

import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit._time_shapes import (
    PER_POSITION,
    PER_ROW,
    SINGLE,
    classify_time,
    layout_of,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import total_noise
from dlmkit.models._prefix_cache import (
    check_cache,
    check_committed,
    layer_lengths,
    restore,
)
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
from dlmkit.types import DiffusionState, LossOutput, Prediction, _check_layout

IGNORE_INDEX = -100
"""The label of a position that the loss leaves out, as in transformers."""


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


TIME_INPUTS = ("t", "total_noise")
"""What the network may be conditioned on
(``DiffusionLanguageModelConfig.time_input``)."""

COMPONENTS = ("process", "parameterization", "objective")
"""The components without weights that the configuration holds by registry
configuration, and that ``DiffusionLanguageModel.swap`` replaces."""


def check_parts(
    *,
    representation: nn.Module | None,
    process: object,
    parameterization: object,
    objective: Objective,
    time_input: str,
) -> None:
    """The first part of the composed model's check, which needs no network:
    :func:`dlmkit.protocols.check_components`, then for ``time_input =
    "total_noise"`` a process that satisfies ``HasInterpolatingMarginal``
    and a total noise at ``t = 1`` that is finite in float64 and in float32
    (the schedule is evaluated at a time made on the default device).

    Raises:
        IncompatibleComponentsError: If the parts do not fit.
        TypeError, ValueError: For malformed declarations.
    """
    check_components(
        process=process,
        parameterization=parameterization,
        objective=objective,
        representation=representation,
    )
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


def check_network(
    *,
    network: nn.Module,
    representation: nn.Module | None,
    process: object,
    objective: Objective,
) -> None:
    """The second part of the composed model's check: the checks against the
    network (and the process's capability declaration), which read
    declarations only. In the order that
    :func:`~dlmkit.models.diffusion_language_model.modeling_diffusion_language_model.check_assembly`
    describes.

    Raises:
        IncompatibleComponentsError: If the parts do not fit.
        TypeError, ValueError: For malformed declarations.
    """
    network_name = type(network).__name__
    process_name = type(process).__name__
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


class PredictionParts(Protocol):
    """What :func:`predict` reads and calls, each at its point of use.

    ``network`` gives the declarations that are read (``state_type``,
    ``capabilities``, ``state_inputs``, ``reads_tokens``,
    ``cache_layer_types``); ``call(network, inputs)`` computes the network's
    output from that network; ``predict_cached`` is the cached call
    (:func:`predict_cached` or a caller's dispatch to it)."""

    @property
    def network(self) -> nn.Module: ...

    @property
    def parameterization(self) -> Parameterization: ...

    @property
    def process(self) -> GenerativeProcess: ...

    @property
    def time_input(self) -> str: ...

    def call(self, network: nn.Module, inputs: dict[str, Any]) -> Any: ...

    def predict_cached(
        self,
        state: DiffusionState,
        time: Tensor,
        kind: str,
        times: dict[str, tuple[str, Tensor]],
        cache: DynamicCache,
        commit_until: int | None,
    ) -> Prediction: ...


def predict(
    parts: PredictionParts,
    state: DiffusionState,
    *,
    cache: DynamicCache | None = None,
    commit_until: int | None = None,
) -> Prediction:
    """The prediction for ``state`` as :meth:`DiffusionLanguageModel.predict`
    describes it, from the ``parts`` read where they are used."""
    network = parts.network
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
    if state.target_time is not None and parts.time_input == "total_noise":
        raise IncompatibleComponentsError(
            "the state has a target_time, but the model gives its network the "
            'total noise as the time input (time_input = "total_noise"), and '
            "no conversion of a target time to the total noise is defined; "
            'use time_input = "t" or a state without target_time'
        )
    carried = [
        name for name in ("clean_tokens", "log_snr") if getattr(state, name) is not None
    ]
    if carried and parts.time_input == "total_noise":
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
        _check_cache_components(network, parts.parameterization, state)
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
    if parts.time_input == "total_noise":
        value, rounded = _total_noise(parts.process, time)
        bad = ~(torch.isfinite(value) & torch.isfinite(rounded))
        if bool(bad.any()):
            i = tuple(bad.nonzero()[0].tolist())
            raise ValueError(
                f"the total noise is not finite at t[{', '.join(map(str, i))}] "
                f"= {time[i].item()}"
            )
        time = rounded
    if cache is not None:
        return parts.predict_cached(state, time, kind, times, cache, commit_until)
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
    raw = parts.call(network, inputs).logits
    prediction = parts.parameterization(raw, state, process=parts.process)
    for field in parts.parameterization.provides:
        if not prediction.has(field):
            raise IncompatibleComponentsError(
                f"{type(parts.parameterization).__name__} declares {field} in "
                "`provides` but returned a prediction without it"
            )
    return prediction


def predict_cached(
    parts: PredictionParts,
    state: DiffusionState,
    time: Tensor,
    kind: str,
    times: dict[str, tuple[str, Tensor]],
    cache: DynamicCache,
    commit_until: int | None,
) -> Prediction:
    """The cached call of :func:`predict`, after the checks of the state
    and the components; ``time`` is the network's time input for the
    whole state, of the kind ``kind``, and ``times`` the kind and the
    network's form of the target time and the log-SNR, by name (only
    those the state has)."""
    batch, length = state.x.shape[0], state.x.shape[1]
    start = check_cache(
        cache,
        batch,
        getattr(parts.network, "cache_layer_types", (DynamicLayer,)),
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
    network = parts.network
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
            None if state.attention_mask is None else state.attention_mask[:, start:]
        ),
    )
    lengths = layer_lengths(cache)
    try:
        raw = parts.call(network, inputs).logits
        prediction = parts.parameterization(raw, part, process=parts.process)
        for field in parts.parameterization.provides:
            if not prediction.has(field):
                raise IncompatibleComponentsError(
                    f"{type(parts.parameterization).__name__} declares {field} "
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


def objective_loss(
    model: Any,
    input_ids: Tensor | None,
    mask: Tensor | None,
    labels: Tensor | None,
    generator: torch.Generator | None,
    state_fields: dict[str, Tensor],
) -> LossOutput:
    """The output of ``model.objective`` on a training batch, as
    :meth:`DiffusionLanguageModel.forward` describes it without
    ``timestep``; ``model`` is what the objective receives (and predicts
    with), and its ``objective`` is read at each use."""
    parameters = inspect.signature(model.objective.forward).parameters
    _check_objective_inputs(type(model.objective).__name__, parameters, state_fields)
    clean, target_mask = _targets(input_ids, labels, mask)
    if target_mask is None:
        # Without context positions, the call of an objective that predates
        # target masks.
        return model.objective(model, clean, mask, generator=generator, **state_fields)
    else:
        if "target_mask" not in parameters:
            raise ValueError(
                f"{type(model.objective).__name__} does not take a target_mask, "
                "so it cannot train on a batch with context positions "
                "(labels of -100 at valid positions)"
            )
        return model.objective(
            model,
            clean,
            mask,
            generator=generator,
            target_mask=target_mask,
            **state_fields,
        )


def prediction_state(
    network: nn.Module,
    input_ids: Tensor | None,
    latents: Tensor | None,
    timestep: Tensor,
    mask: Tensor | None,
    state_fields: dict[str, Tensor],
) -> DiffusionState:
    """The state of :meth:`DiffusionLanguageModel.forward` with ``timestep``:
    of the class ``network`` reads, built from the inputs."""
    reads_tokens = getattr(network, "reads_tokens", True)
    x = input_ids if reads_tokens else latents
    if x is None:
        name = "input_ids" if reads_tokens else "latents"
        raise ValueError(f"{type(network).__name__} reads {name}; give it")
    state_type = getattr(network, "state_type", DiffusionState)
    return state_type(x=x, t=timestep, attention_mask=mask, **state_fields)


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
