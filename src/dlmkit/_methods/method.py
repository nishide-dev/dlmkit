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

A method checks its components among themselves once, when it is built
(``swap`` builds a new one). The method holds no representation: an
embedding table is the model's, and the model declares how it is read (its
``token_representation``). So the representation an objective requires is
checked by ``bind``, against the model's declaration, with the other
declarations of the network: the capabilities, the vocabulary and the state
type. It cannot tell which method a checkpoint was trained with: weights
trained with another method bind without error when the declarations fit,
and nothing chooses a method for a checkpoint.
"""

import copy
import sys
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
from transformers import DynamicCache

from dlmkit._devices import model_device
from dlmkit.models import _prediction
from dlmkit.models._layers import bool_mask
from dlmkit.models.diffusion_language_model import (
    configuration_diffusion_language_model as composed_config,
)
from dlmkit.models.diffusion_language_model import (
    modeling_diffusion_language_model as composed_model,
)
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import check_components
from dlmkit.types import DiffusionState, LossOutput, Prediction

COMPONENTS = composed_config.COMPONENTS
TIME_INPUTS = composed_config.TIME_INPUTS

_KINDS: dict[str, type] = {
    "process": GenerativeProcess,
    "parameterization": Parameterization,
    "objective": Objective,
}

# Only DiffusionMethod.bind builds a BoundMethod: its __init__ takes this key.
_BIND_KEY = object()


def _check_kind(name: str, component: object) -> None:
    kind = _KINDS[name]
    if not isinstance(component, kind):
        raise TypeError(
            f"{name} must be a {kind.__name__}, got {type(component).__name__}"
        )


def _probe_device(process: GenerativeProcess) -> torch.device:
    """The device of the schedule's first tensor (else the process's first
    tensor, else the CPU), where the total-noise check evaluates the
    schedule. Nothing is moved."""
    schedule = getattr(process, "schedule", None)
    for module in (schedule, process):
        if isinstance(module, nn.Module):
            for tensor in (*module.buffers(), *module.parameters()):
                return tensor.device
    return torch.device("cpu")


def _requires_representation(objective: Objective) -> bool:
    """Whether ``objective`` declares a representation requirement of the
    right shape (a non-empty tuple of classes). A malformed declaration
    counts as none here, so that the check at construction refuses it, as
    before."""
    value = getattr(objective, "requires_representation", ())
    return (
        isinstance(value, tuple)
        and len(value) > 0
        and all(isinstance(protocol, type) for protocol in value)
    )


def _without_representation_requirement(objective: Objective) -> Objective:
    """What construction checks in place of ``objective``: ``objective``
    itself when it requires no representation, else a shallow copy of it
    (same class, same attributes and children) whose
    ``requires_representation`` is empty, so that its ``check`` runs every
    other check. ``objective`` is not changed."""
    if not _requires_representation(objective):
        return objective
    stand_in = copy.copy(objective)
    stand_in.__dict__["requires_representation"] = ()
    return stand_in


def declared_representation(network: nn.Module) -> nn.Module | None:
    """The representation that ``network`` (the model inside its wrappers)
    declares, its ``token_representation``, or ``None`` when it declares
    none."""
    return getattr(network, "token_representation", None)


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

    The components are its child modules; they and ``time_input`` are
    read-only: replace a component with :meth:`swap`, which returns a new
    method, and build a new method for another time input. The method holds
    no network and no representation: an objective that requires a
    representation (``requires_representation``) is built, and ``bind``
    checks the requirement against the representation the model declares.

    Construction checks the method by itself, once, as the composed model
    checks its parts when it is built: the composed model's first check
    (:func:`~dlmkit.models.diffusion_language_model.modeling_diffusion_language_model.check_parts`,
    without a representation): the components among themselves (the
    objective's ``check`` among them) and, for ``time_input =
    "total_noise"``, a finite total noise at ``t = 1``, which evaluates the
    schedule on the device its tensors are on at construction (normally the
    CPU). The objective's representation requirement is left out of it: the
    objective's ``check`` runs on a shallow copy of the objective whose
    ``requires_representation`` is empty (the objective itself is not
    changed), so every other check of the objective runs. A malformed
    requirement (not a tuple of classes) is not left out, and is refused
    here. An objective's own ``check`` sees ``None`` as the representation
    here: one that refuses ``None`` by other means than the declaration, or
    reads the representation without allowing for ``None``, fails here,
    although it might accept a model's declaration. A method that
    fails the check is not built. Nothing checks the method again: not after
    ``.to(...)``, nor after a schedule's tensors are changed in place.

    ``bind(model)`` checks the method against a model and returns the
    :class:`BoundMethod` that objectives, samplers and evaluation take;
    ``loss(model, batch)`` binds and computes the training loss. The check
    against the model runs at every ``bind``, so at every ``loss``. It
    compares declarations only (capabilities, vocabulary, state type): it
    cannot tell which method a checkpoint was trained with, so weights
    trained with another method bind without error when the declarations
    fit. Nothing selects a method for a checkpoint, and nothing here
    generates: sample with a sampler (``sampler.sample(method.bind(model),
    ...)``).

    Binding moves nothing: the method's tensors (a schedule's buffers, for
    example) stay where they are, and ``model.to(...)`` does not reach the
    method, which the model does not hold. Put the method on the model's
    device, or move both through the bound object (``bound.to(...)``, which
    moves its two children).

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
        IncompatibleComponentsError: If the components do not fit together.
            The schedule is evaluated on the device of its first tensor
            (else the process's first tensor, else the CPU); a schedule with
            tensors on several devices, or with tensors it does not
            register, may fail there.
    """

    process: GenerativeProcess
    parameterization: Parameterization
    objective: Objective
    time_input: str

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
        with torch.device(_probe_device(process)):
            composed_model.check_parts(
                representation=None,
                time_input=time_input,
                process=process,
                parameterization=parameterization,
                objective=_without_representation_requirement(objective),
            )
        for name, part in parts.items():
            self._modules[name] = part
        self.__dict__["time_input"] = time_input
        self.__dict__["_assembled"] = True

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_assembled", False):
            if name in COMPONENTS:
                raise AttributeError(
                    f"{name} is replaced with method.swap({name}=...), which "
                    "checks the combination and returns a new method"
                )
            if name == "time_input":
                raise AttributeError(
                    "time_input is read-only: build a new method for another time input"
                )
        super().__setattr__(name, value)

    def bind(self, model: nn.Module) -> "BoundMethod":
        """Check this method against ``model`` and return them bound.

        ``model`` may be wrapped for training (``DistributedDataParallel``,
        ``DataParallel``, a PEFT ``PeftModel``): the declarations are read
        from the model inside (see :func:`unwrapped`), and every call goes
        through ``model`` as given. A ``torch.compile`` wrapper is not
        removed: the capabilities are then read from the wrapper's class,
        which declares none, so a compiled model can be refused for what it
        supports (the representation is read through the wrapper, which
        passes attributes on). Binding moves nothing (see the class).

        The representation is the one the model inside its wrappers declares
        (its ``token_representation``; ``None`` when it declares none), which
        the bound object gives as its ``representation``. When the model
        declares one, or the objective requires one, the components are
        checked with it first, as the composed model checks them with its own
        (:func:`dlmkit.protocols.check_components`: the objective's ``check``,
        then the parameterization's declarations), so that a model that
        declares none, or one whose declaration the objective refuses, is
        refused with the composed model's message. Otherwise construction has
        made that check, without a representation. Then the
        composed model's second check
        (:func:`~dlmkit.models.diffusion_language_model.modeling_diffusion_language_model.check_network`,
        with that representation); the rest of the first ran at
        construction. It reads declarations, and in the check of the
        components whatever the objective's ``check`` reads (which may
        evaluate the schedule, on its device as at construction); it cannot
        tell which method the weights were trained with.

        Raises:
            TypeError: If ``model`` is not an ``nn.Module``.
            IncompatibleComponentsError: If the model and the method do not
                fit.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"bind takes the model as an nn.Module, got {type(model).__name__}"
            )
        network = unwrapped(model)
        representation = declared_representation(network)
        # Without a declaration and a requirement, construction has made this
        # very check. It is not repeated: bind runs at every loss, and an
        # objective's check may evaluate the schedule.
        if representation is not None or _requires_representation(self.objective):
            with torch.device(_probe_device(self.process)):
                check_components(
                    process=self.process,
                    parameterization=self.parameterization,
                    objective=self.objective,
                    representation=representation,
                )
        composed_model.check_network(
            network=network,
            representation=representation,
            process=self.process,
            objective=self.objective,
        )
        return BoundMethod(self, model, _key=_BIND_KEY)

    def loss(
        self,
        model: nn.Module,
        batch: Mapping[str, Tensor],
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """The training loss of ``model`` on ``batch``: ``self.bind(model)(
        **batch, generator=generator)``, so the model is checked on every
        call.

        Raises:
            IncompatibleComponentsError: As :meth:`bind`.
        """
        return self.bind(model)(**batch, generator=generator)

    def swap(self, **components: Any) -> "DiffusionMethod":
        """A new method with components replaced.

        Each keyword is ``process``, ``parameterization`` or ``objective``,
        given as a component. The new method owns deep copies of every
        component, the replacements included, and is built from them, so its
        construction checks the copies (not the components given, nor this
        method's); if they are refused, the copies are discarded and nothing
        is left behind. Neither this method nor a component passed in is
        changed: not their tensors, not their modes, not their owners, so a
        component of another method can be passed. As in the composed
        model's ``swap``, the new components take this method's training
        mode (set on the copies); the unchanged ones keep their own, but a
        module that a replacement shares with an unchanged component in the
        copy takes the new mode too. Copying costs the memory and time of
        every tensor the components hold (a schedule's buffers, for
        example), and copies what a custom component references, too. The
        check against a model is the next :meth:`bind`'s.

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
        parts = {name: components.get(name, getattr(self, name)) for name in COMPONENTS}
        # One pass, so that a tensor or module two components share is
        # copied once and stays shared in the copies.
        copies = copy.deepcopy(parts)
        for name in components:
            copies[name].train(self.training)
        new = DiffusionMethod(**copies, time_input=self.time_input)
        new.training = self.training
        return new


class BoundMethod(nn.Module):
    """A model bound to a :class:`DiffusionMethod`; built by
    :meth:`DiffusionMethod.bind` only.

    What objectives, samplers and evaluation take, as they take the composed
    model: ``process``, ``parameterization``, ``objective`` (the method's),
    ``representation`` (the model's own, when it declares one, else
    ``None``), ``predict(state)`` and, as ``forward``, the training loss. The
    prediction and the loss are computed by the same functions as the
    composed model's.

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
    afterwards, also after an exception. The bound object's own mode
    (``training``) is the model's when it is bound; binding changes no
    child's mode.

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
        # The model's mode, as the composed model's own flag is its mode; set
        # on this object alone, the children keep theirs.
        self.training = model.training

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
    def representation(self) -> nn.Module | None:
        """How the embedding table that the model holds is read, where the
        model inside its wrappers declares it (its ``token_representation``),
        for the objectives and samplers that read it; else ``None``. The
        method has no representation: ``bind`` checked an objective's
        requirement against this declaration."""
        return declared_representation(self.network)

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
        """The device on which to create the inputs of the model inside its
        wrappers: its ``device``, or that of its first parameter, or the CPU;
        while Accelerate offloads that parameter, the execution device of the
        first of its hooks that has one, on the wrappers or inside.

        Raises:
            IncompatibleComponentsError: If the model is on the meta device
                and no Accelerate hook names the device its calls run on.
        """
        return model_device(self.network, self.model)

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
