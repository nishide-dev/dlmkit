"""A diffusion method held outside the model, and the model bound to it.

:class:`DiffusionMethod` holds the process, the parameterization and the
objective of a method; the network is a model (a ``PreTrainedModel``
such as :class:`~dlmkit.models.TransformerModel`) that the method does not
own. ``method.bind(model)`` checks that the two fit and returns a
:class:`BoundMethod`, the object that objectives, samplers and evaluation
take: it has ``process``, ``parameterization``, ``objective``,
``representation``, ``predict`` and, as ``forward``, the training loss.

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
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
from transformers import DynamicCache

from dlmkit._devices import model_device
from dlmkit.models import _prediction
from dlmkit.models._layers import bool_mask
from dlmkit.models._prediction import COMPONENTS, TIME_INPUTS
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import check_components
from dlmkit.types import DiffusionState, LossOutput, Prediction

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


def holds_bound_method(model: nn.Module) -> bool:
    """Whether ``model`` is a :class:`BoundMethod`, also inside the wrappers
    that :func:`unwrapped` removes and those of ``torch.compile``.

    The latter are recognised by their type, and only when the module that
    defines it has been imported (``torch.compile`` imports it): a module of
    the user's own may have a child under the same name.
    """
    while True:
        model = unwrapped(model)
        dynamo = sys.modules.get("torch._dynamo.eval_frame")
        if dynamo is None or not isinstance(model, dynamo.OptimizedModule):
            return isinstance(model, BoundMethod)
        model = cast(nn.Module, model._orig_mod)


class DiffusionMethod(nn.Module):
    """The process, the parameterization and the objective of a diffusion
    method, with the network's time input, outside any model.

    The components are its child modules; they and ``time_input`` are
    read-only: replace a component with :meth:`swap`, which returns a new
    method, and build a new method for another time input. The method holds
    no network and no representation: an objective that requires a
    representation (``requires_representation``) is built, and ``bind``
    checks the requirement against the representation the model declares.

    Construction checks the method by itself, once, before any model is given
    (:func:`~dlmkit.models._prediction.check_parts`, without a representation):
    the components among themselves (the objective's ``check`` among them) and,
    for ``time_input = "total_noise"``, a finite total noise at ``t = 1``, which
    evaluates the schedule on the device its tensors are on at construction
    (normally the CPU). The objective's representation requirement is left out
    of it: the objective's ``check`` runs on a shallow copy of the objective
    whose ``requires_representation`` is empty (the objective itself is not
    changed), so every other check of the objective runs. A malformed
    requirement (not a tuple of classes) is not left out, and is refused here.
    An objective's own ``check`` sees ``None`` as the representation here: one
    that refuses ``None`` by other means than the declaration, or reads the
    representation without allowing for ``None``, fails here, although it might
    accept a model's declaration. A method that fails the check is not built.
    Nothing checks the method again: not after ``.to(...)``, nor after a
    schedule's tensors are changed in place.

    ``bind(model)`` checks the method against a model and returns the
    :class:`BoundMethod` that objectives, samplers and evaluation take;
    ``loss(model, batch)`` binds and computes the training loss. The check
    against the model runs at every ``bind``, so at every ``loss``. It
    compares declarations only (capabilities, vocabulary, state type): it
    cannot tell which method a checkpoint was trained with, so weights
    trained with another method bind without error when the declarations
    fit. Nothing selects a method for a checkpoint, and nothing here
    generates: sample with a sampler (``sampler.sample(model, method=method,
    ...)``, which binds).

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
            at that time.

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
            _prediction.check_parts(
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
        declares one, or the objective requires one, the components are checked
        with it first (:func:`dlmkit.protocols.check_components`: the
        objective's ``check``, then the parameterization's declarations), so
        that a model that declares none, or one whose declaration the objective
        refuses, is refused. Otherwise construction has made that check, without
        a representation. Then the checks against the network
        (:func:`~dlmkit.models._prediction.check_network`, with that
        representation). It reads declarations, and in the check of the
        components whatever the objective's ``check`` reads (which may evaluate
        the schedule, on its device as at construction); it cannot tell which
        method the weights were trained with.

        Raises:
            TypeError: If ``model`` is not an ``nn.Module``, or is already
                bound to a method.
            IncompatibleComponentsError: If the model and the method do not
                fit.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"bind takes the model as an nn.Module, got {type(model).__name__}"
            )
        if holds_bound_method(model):
            raise TypeError(
                "the model is already bound to a method; bind the model itself "
                "(bound.model)"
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
        _prediction.check_network(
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

        Each keyword is ``process``, ``parameterization`` or ``objective``, given as a
        component. The new method owns deep copies of every component, the replacements
        included, and is built from them, so its construction checks the copies (not the
        components given, nor this method's); if they are refused, the copies are
        discarded and nothing is left behind. Neither this method nor a component passed
        in is changed: not their tensors, not their modes, not their owners, so a
        component of another method can be passed. The new components take this method's
        training mode (set on the copies); the unchanged ones keep their own, but a
        module that a replacement shares with an unchanged component in the copy takes
        the new mode too. Copying costs the memory and time of every tensor the
        components hold (a schedule's buffers, for example), and copies what a custom
        component references, too. The check against a model is the next :meth:`bind`'s.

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

    What objectives, samplers and evaluation take: ``process``, ``parameterization``,
    ``objective`` (the method's), ``representation`` (the model's own, when it declares
    one, else ``None``), ``predict(state)`` and, as ``forward``, the training loss.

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
        # The model's mode, set on this object alone, the children keep theirs.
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
        and the components; ``time`` is the network's time input for the
        whole state, of the kind ``kind``, and ``times`` the kind and the
        network's form of the target time and the log-SNR, by name (only
        those the state has)."""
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
        layer per attention layer when ``p > 0``, and refuses a cache, an
        empty one included, while its layers are checkpointed (LLaDA, Dream,
        Nemotron-Labs-Diffusion, Nemotron-Labs-Sigma and DiffusionGemma with
        gradient checkpointing on, in training mode with gradients enabled;
        ``IncompatibleComponentsError``). After the network and the
        parameterization, a call that commits (``c > p``) checks that the
        cache has at least one layer and that every layer holds at least
        ``c`` positions (``ValueError``): it verifies only that the positions
        it commits were written, not the network's declaration. A call with
        ``c = p`` checks nothing.

        If the call raises (in any layer, in the parameterization, in the check
        of the committed positions, while cutting the layers back to ``c`` after
        them, or a ``KeyboardInterrupt``), every layer that existed is cut back
        to its length at the start, so its length, keys and values are those it
        had; a layer the call created is left initialised with no positions (and
        the batch size it was written with). If the cut itself fails, a note is
        added to the error: the cache must then be discarded. transformers'
        ``DynamicSlidingWindowLayer`` (which only the DiffusionGemma network
        takes) refuses the cut once it reports ``sliding_window`` positions or
        more: a call that fails after writing that far, or that commits fewer
        positions than it wrote (``commit_until=None`` included), then raises
        with that note.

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
                when the method is bound or sampling starts), or a target
                time, clean tokens or a log-SNR with ``time_input =
                "total_noise"``; with a cache, as listed above.
            ValueError: With a cache, as listed above; and ``commit_until``
                without a cache.
            TypeError: If ``cache`` is not a ``DynamicCache``.
        """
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
        """The training loss on clean sequences.

        Three kinds of position:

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

        Extra keywords (any keyword this method does not name, such as a class
        label) are model-specific inputs, as in transformers: each is passed by
        keyword to the objective's ``forward``, which must name it as a
        parameter that can be passed by keyword. The names the model fills
        itself (the objective's first three positional parameters, ``generator``
        and ``target_mask``) do not count, nor does a ``**kwargs`` parameter.
        Any other keyword raises ``TypeError``, naming the objective and the
        keywords it takes.

        Returns the objective's output. A prediction is :meth:`predict`'s, so
        ``timestep`` and ``latents`` are refused.

        Raises:
            ValueError: If the inputs are missing or of another shape, context
                positions have no ``input_ids``, or the objective cannot keep a
                context clean.
            TypeError: For ``timestep`` or ``latents``, or an extra keyword that
                the objective does not take.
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
