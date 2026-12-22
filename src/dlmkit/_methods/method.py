"""A diffusion method held outside the model, and the model bound to it.

:class:`DiffusionMethod` holds the process, the parameterization and the
objective of a method; the network is a plain model (a ``PreTrainedModel``
such as :class:`~dlmkit.models.TransformerModel`) that the method does not
own. ``method.bind(model)`` checks that the two fit and returns a
:class:`BoundMethod`, the object that objectives, samplers and evaluation
take: it has the composed model's ``process``, ``parameterization``,
``objective``, ``representation``, ``predict`` and training ``forward``, and
computes them with the same functions as the composed model
(:mod:`dlmkit.models._prediction`).

The check that ``bind`` runs compares declarations: the capabilities, the
vocabulary, the state type and the time input that the network and the
components declare. It cannot tell which method a checkpoint was trained
with: weights trained with another method bind without error when the
declarations fit, and nothing chooses a method for a checkpoint.
"""

import copy
import math
import sys
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import _prediction
from dlmkit.models._layers import bool_mask
from dlmkit.models._prediction import _total_noise
from dlmkit.models.diffusion_language_model import (
    configuration_diffusion_language_model as composed_config,
)
from dlmkit.models.diffusion_language_model import (
    modeling_diffusion_language_model as composed_model,
)
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasInterpolatingMarginal, check_components, unsatisfied
from dlmkit.types import DiffusionState, LossOutput, Prediction

COMPONENTS = composed_config.COMPONENTS
TIME_INPUTS = composed_config.TIME_INPUTS
check_assembly = composed_model.check_assembly

_KINDS: dict[str, type] = {
    "process": GenerativeProcess,
    "parameterization": Parameterization,
    "objective": Objective,
}

# Only DiffusionMethod.bind builds a BoundMethod: its __init__ takes this key.
_BIND_KEY = object()

# The key in a DiffusionMethod's __dict__ of the remembered outcome of the
# checks of its components among themselves: absent before the first check,
# then None (passed) or the error to raise again.
_OUTCOME = "_parts_outcome"


def _check_kind(name: str, component: object) -> None:
    kind = _KINDS[name]
    if not isinstance(component, kind):
        raise TypeError(
            f"{name} must be a {kind.__name__}, got {type(component).__name__}"
        )


def _probe_device(process: GenerativeProcess) -> torch.device:
    """The device of the schedule's tensors (else the process's), where the
    check of the total noise evaluates the schedule; the CPU for a process
    without tensors. Nothing is moved."""
    schedule = getattr(process, "schedule", None)
    for module in (schedule, process):
        if isinstance(module, nn.Module):
            for tensor in (*module.buffers(), *module.parameters()):
                return tensor.device
    return torch.device("cpu")


def _check_parts(
    process: GenerativeProcess,
    parameterization: Parameterization,
    objective: Objective,
    time_input: str,
) -> None:
    """The checks of the components among themselves, the first part of
    :func:`~dlmkit.models.diffusion_language_model.modeling_diffusion_language_model.check_assembly`:
    :func:`dlmkit.protocols.check_components` without a representation, and
    for ``time_input = "total_noise"`` a process with an interpolating
    marginal whose total noise at ``t = 1`` is finite in float64 and float32.
    The time at which the schedule is evaluated is made on the schedule's
    device (:func:`_probe_device`) by the caller."""
    check_components(
        process=process,
        parameterization=parameterization,
        objective=objective,
        representation=None,
    )
    if time_input != "total_noise":
        return
    name = type(process).__name__
    problems = unsatisfied(process, HasInterpolatingMarginal)
    if problems:
        raise IncompatibleComponentsError(
            "time_input 'total_noise' requires a process satisfying "
            f"HasInterpolatingMarginal, but {name} does not: {'; '.join(problems)}"
        )
    value, rounded = _total_noise(process, torch.ones(1, dtype=torch.float64))
    if not (math.isfinite(float(value[0])) and math.isfinite(float(rounded[0]))):
        raise IncompatibleComponentsError(
            f"time_input 'total_noise' needs a finite total noise at t = 1, but "
            f"the schedule of {name} gives {float(value[0])} in float64 "
            f"({float(rounded[0])} in float32); use an eps above 0 that float64 "
            "resolves, such as 1e-3"
        )


def unwrapped(model: nn.Module) -> nn.Module:
    """The model inside the wrappers that training puts around it: the
    ``module`` of ``DistributedDataParallel`` and ``DataParallel``, and the
    base model (``get_base_model()``) of a PEFT ``PeftModel``, repeatedly.

    A ``PeftModel`` is recognised only when PEFT has been imported (a model
    cannot be one otherwise); PEFT is never imported here.

    Other wrappers are kept, among them the ``OptimizedModule`` of
    ``torch.compile``.
    """
    while True:
        if isinstance(model, DistributedDataParallel | DataParallel):
            model = model.module
            continue
        peft = sys.modules.get("peft")
        if peft is not None and isinstance(model, peft.PeftModel):
            model = model.get_base_model()
            continue
        return model


class DiffusionMethod(nn.Module):
    """The process, the parameterization and the objective of a diffusion
    method, with the network's time input, outside any model.

    The components are its child modules and are read-only: replace one with
    :meth:`swap`, which returns a new method. The method holds no network and
    no representation: the objectives that need one are refused.

    ``bind(model)`` checks the method against a model and returns the
    :class:`BoundMethod` that objectives, samplers and evaluation take;
    ``loss(model, batch)`` binds and computes the training loss. The check
    runs at every ``bind``, so at every ``loss``. It compares declarations
    only (capabilities, vocabulary, state type, time input): it cannot tell
    which method a checkpoint was trained with, so weights trained with
    another method bind without error when the declarations fit. Nothing
    selects a method for a checkpoint, and nothing here generates: sample
    with a sampler (``sampler.sample(method.bind(model), ...)``).

    Binding moves nothing: the method's tensors (a schedule's buffers, for
    example) stay where they are, and ``model.to(...)`` does not reach the
    method, which the model does not hold. Put the method on the model's
    device, or move both through the bound object (``bound.to(...)``, which
    moves its two children). The check of the total noise (``time_input =
    "total_noise"``) evaluates the schedule on the device of its tensors.

    Args:
        process: The forward process.
        parameterization: The map from the network's output to a prediction.
        objective: The training objective.
        time_input: What the network is conditioned on: ``"t"``, the time,
            or ``"total_noise"``, the total noise of the process's schedule
            at that time (as ``DiffusionLanguageModelConfig.time_input``).

    Raises:
        TypeError: If a component is not of its kind.
        ValueError: If ``time_input`` is not one of the two names.
    """

    process: GenerativeProcess
    parameterization: Parameterization
    objective: Objective

    def __init__(
        self,
        process: GenerativeProcess,
        parameterization: Parameterization,
        objective: Objective,
        *,
        time_input: str = "t",
    ) -> None:
        super().__init__()
        if time_input not in TIME_INPUTS:
            raise ValueError(
                f"time_input must be one of {TIME_INPUTS}, got {time_input!r}"
            )
        parts = {
            "process": process,
            "parameterization": parameterization,
            "objective": objective,
        }
        for name, part in parts.items():
            _check_kind(name, part)
        for name, part in parts.items():
            self._modules[name] = part
        self.time_input = time_input
        self.__dict__["_assembled"] = True

    def __setattr__(self, name: str, value: Any) -> None:
        if name in COMPONENTS and self.__dict__.get("_assembled", False):
            raise AttributeError(
                f"{name} is replaced with method.swap({name}=...), which checks "
                "the combination and returns a new method"
            )
        super().__setattr__(name, value)

    def bind(self, model: nn.Module) -> "BoundMethod":
        """Check this method against ``model`` and return them bound.

        ``model`` may be wrapped for training (``DistributedDataParallel``,
        ``DataParallel``, a PEFT ``PeftModel``): the declarations are read
        from the model inside (see :func:`unwrapped`), and every call goes
        through ``model`` as given. A ``torch.compile`` wrapper is not
        removed: the declarations are then read from the wrapper's class,
        which declares no capability, so a compiled model can be refused for
        what it supports. Binding moves nothing (see the class). The check
        is the composed model's
        (:func:`~dlmkit.models.diffusion_language_model.modeling_diffusion_language_model.check_assembly`,
        without a representation). It compares the declarations of the
        network and the components; it cannot tell which method the weights
        were trained with.

        The checks of the components among themselves, among them the
        evaluation of the schedule for ``time_input = "total_noise"``, run
        once per method, at its first ``bind`` (at :meth:`swap` for a
        swapped one), as the composed model runs them once at construction:
        their outcome, a pass or the error raised again, is remembered and
        kept by a copy (``copy.deepcopy``, pickling). The checks against the
        network read declarations only and run at every ``bind``. A
        schedule's tensors changed in place after the first check are not
        checked again. The schedule is evaluated on the device of its first
        tensor (else the process's, else the CPU); a schedule with tensors on
        several devices, or with tensors it does not register, may fail
        there.

        Raises:
            TypeError: If ``model`` is not an ``nn.Module``.
            IncompatibleComponentsError: If the model and the method do not
                fit.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"bind takes the model as an nn.Module, got {type(model).__name__}"
            )
        self._check_own_parts()
        # The composed check with the time input "t" is the same check
        # without the total-noise part, the only part that reads the time
        # input and evaluates a tensor: _check_own_parts ran it, in the same
        # order (after check_components, before the network's checks).
        check_assembly(
            network=unwrapped(model),
            representation=None,
            process=self.process,
            parameterization=self.parameterization,
            objective=self.objective,
            time_input="t",
        )
        return BoundMethod(self, model, _key=_BIND_KEY)

    def _check_own_parts(self) -> None:
        """Check the components among themselves (:func:`_check_parts`) the
        first time, on the schedule's device, and remember the outcome: later
        calls pass, or raise the remembered error again, without evaluating
        the schedule. The components cannot be replaced, so the outcome
        holds for this method."""
        if _OUTCOME not in self.__dict__:
            try:
                with torch.device(_probe_device(self.process)):
                    _check_parts(
                        self.process,
                        self.parameterization,
                        self.objective,
                        self.time_input,
                    )
            except (IncompatibleComponentsError, TypeError, ValueError) as error:
                self.__dict__[_OUTCOME] = error
                raise
            self.__dict__[_OUTCOME] = None
        error = self.__dict__[_OUTCOME]
        if error is not None:
            raise error.with_traceback(None)

    def loss(
        self,
        model: nn.Module,
        batch: Mapping[str, Tensor],
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """The training loss of ``model`` on ``batch``: ``self.bind(model)(
        **batch, generator=generator)``, so the model is checked on every
        call (the components among themselves only once, see :meth:`bind`).

        Raises:
            IncompatibleComponentsError: As :meth:`bind`.
        """
        return self.bind(model)(**batch, generator=generator)

    def swap(self, **components: Any) -> "DiffusionMethod":
        """A copy of this method with components replaced.

        Each keyword is ``process``, ``parameterization`` or ``objective``,
        given as a component. The copy owns deep copies of every component,
        the replacements included. Neither this method nor a
        component passed in is changed: not their tensors, not their modes,
        not their owners, so a component of another method can be passed.
        As in the composed model's ``swap``, the new components take this
        method's training mode (set on the copies); the unchanged ones keep
        their own; a module that a replacement shares with an unchanged
        component in the copy takes the new mode too. Copying costs the
        memory and time of every tensor the components hold (a schedule's
        buffers, for example), and copies what a custom component
        references, too. The copy's components (not the ones given, nor this
        method's) are then checked among themselves, and the copy is
        discarded if they are refused; the outcome is remembered as at a
        first :meth:`bind`, and the check against a model is the next
        ``bind``'s.

        Raises:
            TypeError: For an unknown keyword or a component of the wrong
                kind.
            IncompatibleComponentsError: If the components do not fit
                together.
        """
        unknown = sorted(set(components) - set(COMPONENTS))
        if unknown:
            raise TypeError(
                f"swap() replaces {', '.join(COMPONENTS)}; got {', '.join(unknown)}"
            )
        for name, part in components.items():
            _check_kind(name, part)
        # One memo for both copies: the copy of this method takes the copies
        # of the replacements in place of the replaced components, and a
        # tensor shared between them is copied once.
        memo: dict[int, Any] = {}
        replacements = copy.deepcopy(dict(components), memo)
        for name, part in replacements.items():
            memo[id(getattr(self, name))] = part
        new = copy.deepcopy(self, memo)
        new.__dict__.pop(_OUTCOME, None)  # this method's outcome, not the copy's
        for part in replacements.values():
            part.train(self.training)
        new._check_own_parts()
        return new


class BoundMethod(nn.Module):
    """A model bound to a :class:`DiffusionMethod`; built by
    :meth:`DiffusionMethod.bind` only.

    What objectives, samplers and evaluation take, as they take the composed
    model: ``process``, ``parameterization``, ``objective`` (the method's),
    ``representation`` (``None``), ``predict(state)`` and, as ``forward``,
    the training loss. The prediction and the loss are computed by the same
    functions as the composed model's.

    It is an ``nn.Module`` whose two children are the objects given to
    ``bind``, not copies: ``model`` (as given, a wrapper included) and
    ``method``. Their owners are unchanged (the model is still the caller's,
    the components still the method's), and a ``state_dict`` names the
    model's tensors under ``model.`` and the method's under ``method.``;
    binding the same objects again adds nothing to either. As in any
    ``nn.Module``, a tensor that the model and a component both hold is
    named under both prefixes (``parameters()`` gives it once). Samplers
    and evaluation switch modules to eval mode only for an ``nn.Module``:
    they switch every module of both children, and restore each one's mode
    afterwards, also after an exception.

    The declarations (``network``) are read from the model inside its
    wrappers (:func:`unwrapped`); every call of the network goes through
    ``model`` as given, so a ``DistributedDataParallel`` wrapper's hooks and
    gradient synchronisation run. A ``torch.compile`` wrapper is not
    removed (see :meth:`DiffusionMethod.bind`).

    ``bound.to(...)`` (and ``float()``, ``cuda()``...) moves both children,
    the model and the method; ``model.to(...)`` moves the model alone.
    """

    model: nn.Module
    method: DiffusionMethod

    def __init__(
        self, method: DiffusionMethod, model: nn.Module, *, _key: object = None
    ) -> None:
        if _key is not _BIND_KEY:
            raise TypeError("a BoundMethod is built with method.bind(model)")
        super().__init__()
        self.model = model
        self.method = method

    # --- what the prediction functions read (PredictionParts) -----------------

    @property
    def network(self) -> nn.Module:
        """The model inside its wrappers, whose declarations are read
        (``capabilities``, ``reads_time``, ``state_type``,
        ``cache_layer_types``, ``vocab_size``, ``config``); not a child of
        its own."""
        return unwrapped(self.model)

    @property
    def process(self) -> GenerativeProcess:
        return self.method.process

    @property
    def parameterization(self) -> Parameterization:
        return self.method.parameterization

    @property
    def objective(self) -> Objective:
        return self.method.objective

    @property
    def time_input(self) -> str:
        return self.method.time_input

    @property
    def representation(self) -> None:
        """Always ``None``: the method has no representation."""
        return None

    def call(self, network: nn.Module, inputs: dict[str, Any]) -> Any:
        """The network's output for ``inputs``, computed by calling ``model``
        as given (a wrapper's ``__call__``); ``network``, the model inside,
        gives only the declarations."""
        del network
        return self.model(**inputs)

    def predict_cached(
        self,
        state: DiffusionState,
        time: Tensor,
        kind: str,
        times: dict[str, tuple[str, Tensor]],
        cache: DynamicCache,
        commit_until: int | None,
    ) -> Prediction:
        """The cached call of :meth:`predict`, after the checks of the state
        and the components (as the composed model's ``_predict_cached``)."""
        return _prediction.predict_cached(
            self, state, time, kind, times, cache, commit_until
        )

    # --- what the users of a model read ------------------------------------------

    @property
    def config(self) -> Any:
        """The configuration of the model inside its wrappers."""
        return self.network.config

    @property
    def device(self) -> torch.device:
        """The device of the model inside its wrappers (its ``device``, or
        that of its first parameter, or the CPU)."""
        network = self.network
        found = getattr(network, "device", None)
        if isinstance(found, torch.device):
            return found
        for parameter in network.parameters():
            return parameter.device
        return torch.device("cpu")

    def get_input_embeddings(self) -> nn.Module:
        """The input embeddings of the model inside its wrappers."""
        network = self.network
        get_input_embeddings = getattr(network, "get_input_embeddings", None)
        if not callable(get_input_embeddings):
            raise AttributeError(
                f"{type(network).__name__} has no get_input_embeddings"
            )
        return get_input_embeddings()

    def predict(
        self,
        state: DiffusionState,
        *,
        cache: DynamicCache | None = None,
        commit_until: int | None = None,
    ) -> Prediction:
        """The prediction for ``state``: the parameterization applied to the
        network's output, with the composed model's checks, cache and errors
        (:meth:`dlmkit.models.DiffusionLanguageModel.predict`)."""
        return _prediction.predict(self, state, cache=cache, commit_until=commit_until)

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        labels: Tensor | None = None,
        generator: torch.Generator | None = None,
        **fields: Tensor,
    ) -> LossOutput:
        """The training loss on a batch, by the rules of the composed model's
        training ``forward`` (:meth:`dlmkit.models.DiffusionLanguageModel.forward`
        without ``timestep``): padding, context positions (``labels`` of
        ``-100``) and targets, the objective's draws from ``generator``, and
        the extra keywords passed to the objective. Returns the objective's
        output. A prediction is :meth:`predict`'s, so ``timestep`` and
        ``latents`` are refused.

        Raises:
            TypeError: For ``timestep`` or ``latents``, or an extra keyword
                that the objective does not take.
            ValueError: As the composed model's training ``forward``.
        """
        given = [name for name in ("timestep", "latents") if name in fields]
        if given:
            raise TypeError(
                f"{' and '.join(given)} belong to a prediction: the bound "
                "method's forward computes the training loss; predict with "
                "predict(state)"
            )
        return _prediction.objective_loss(
            self, input_ids, bool_mask(attention_mask), labels, generator, fields
        )
