"""The base class of objectives, and what an objective needs of the model."""

import dataclasses
from abc import ABC, abstractmethod
from typing import Protocol

import torch
from torch import Tensor, nn

from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import check_requirements
from dlmkit.registry import Component
from dlmkit.types import DiffusionState, LossOutput, Prediction


class DenoisingModel(Protocol):
    """What an objective needs of the model it trains.

    The model holds the components and the network; the objective sees only
    these three members, so it does not depend on the model's class. Any
    object with them can be trained by an objective: the composed model, or a
    small stand-in in a test.

    - ``process``: the forward process, which corrupts the data.
    - ``representation``: the map between tokens and a continuous space, or
      ``None`` for a model without one.
    - ``predict(state)``: the prediction for a state, the parameterization
      applied to the network's output. It fills every field that the
      parameterization lists in ``provides``. An objective never calls the
      network itself.
    """

    @property
    def process(self) -> GenerativeProcess: ...

    @property
    def representation(self) -> nn.Module | None: ...

    def predict(self, state: DiffusionState) -> Prediction: ...


class Objective(Component, nn.Module, ABC):
    """The training algorithm of a method: draws times, corrupts, predicts, weights.

    An objective reaches the other components through the model it is given
    (a :class:`DenoisingModel`): it corrupts with ``model.process``, predicts
    with ``model.predict`` and embeds with ``model.representation``. What it
    needs of them it declares in the attributes below, and the model checks
    them with :meth:`check` (through
    :func:`dlmkit.protocols.check_components`) when it is assembled and
    whenever one of its components is replaced. A check that the
    declarations cannot express goes in an override of :meth:`check` that
    calls ``super().check(...)`` first. Each is a tuple, so a single entry
    needs a trailing comma (``("log_probs",)``). They are usually set on the
    class; an objective whose needs depend on its configuration sets them on
    the instance in ``__init__``. Do not annotate them ``ClassVar`` in a
    subclass: they may be set on instances, and type checkers reject a class
    variable that overrides them.

    An objective that builds states of a subclass of ``DiffusionState`` with
    fields of its own (such as ``ELFState``) exposes that class as
    ``state_type``, so that the model can require a network that reads the
    same class. An objective that uses the name ``state_type`` for something
    else must rename it.

    Attributes:
        requires: Capability protocols the process must satisfy.
        requires_representation: Capability protocols the representation must
            satisfy; a model without a representation fails them.
        requires_prediction: Fields of ``Prediction`` the parameterization must
            fill, as declared in its ``provides``.
        requires_network: Capabilities the network must declare in its
            ``capabilities`` (names of
            :data:`dlmkit.protocols.NETWORK_CAPABILITIES`): an objective
            that builds states with an ``attention_structure``,
            ``position_ids`` or a time per position lists
            ``"attention_structure"``, ``"position_ids"`` or
            ``"positionwise_time"``.
        requires_process: Capabilities the process must declare (names of
            :data:`dlmkit.protocols.PROCESS_CAPABILITIES`): an objective that
            corrupts with a time per position lists ``"positionwise_time"``.

    The model checks the last two with
    :func:`dlmkit.protocols.check_capabilities` when it is assembled and
    whenever a component is replaced, after :meth:`check`.
    """

    requires: tuple[type, ...] = ()
    requires_representation: tuple[type, ...] = ()
    requires_prediction: tuple[str, ...] = ()
    # Annotations only: no attributes on the base (absent means nothing is
    # required), so a subclass from before 0.2.0 may still use the names.
    requires_network: tuple[str, ...]
    requires_process: tuple[str, ...]

    def check(
        self, *, process: object, representation: object, parameterization: object
    ) -> None:
        """Check that the components provide what this objective requires.

        :func:`dlmkit.protocols.check_components` calls it first, with the
        components the model would have, before they enter the model, so
        that a rejected combination leaves the model unchanged. This
        implementation calls :func:`dlmkit.protocols.check_requirements`.

        An override calls ``super().check(...)`` first and then raises
        ``IncompatibleComponentsError`` for what the declarations cannot
        express. One that does not call it loses the check of this
        objective's own declarations (``requires``, ``requires_representation``,
        ``requires_prediction``); the parameterization's declarations are
        still checked afterwards. An override must not change the components
        it is given.

        Args:
            process: The process.
            representation: The representation, or ``None``.
            parameterization: The parameterization.

        Raises:
            IncompatibleComponentsError: If the components do not provide what
                this objective requires.
            TypeError: If a declaration is malformed.
            ValueError: If a declaration names an unknown field or guarantee.
        """
        check_requirements(
            self,
            process=process,
            representation=representation,
            parameterization=parameterization,
        )

    @abstractmethod
    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Return the loss of ``model`` on a batch of clean token sequences.

        An objective that needs inputs besides the tokens (a class label, a
        guidance signal) names each as a further parameter that can be
        passed by keyword, such as ``label: Tensor | None = None``. The
        model's training ``forward`` passes it every extra keyword it is
        called with, so a batch key of that name reaches it through
        ``Trainer`` and the Lightning module, and refuses a keyword that no
        such parameter names (a ``**kwargs`` parameter names nothing).

        Args:
            model: The model being trained (see :class:`DenoisingModel`).
            input_ids: Clean token ids, ``[B, L]`` long.
            attention_mask: ``[B, L]`` bool, True at valid (non-padding)
                positions; ``None`` when every position is valid. An invalid
                position is not attended to, not noised and not scored.
            generator: Random number generator for the times and the
                corruption. It does not control dropout in the network, which
                draws from the global random state.
            target_mask: ``[B, L]`` bool, True at the positions to generate
                (the targets), False at the context: a valid context position
                is kept clean (never noised), is attended to, and is not
                scored. ``None`` makes every valid position a target. An
                objective that cannot keep a context clean raises
                ``ValueError`` for a target mask (see
                :func:`reject_target_mask`); the losses are normalised per
                scored (valid target) token.
        """


def check_target_mask(target_mask: Tensor | None, input_ids: Tensor) -> None:
    """Check the target mask an objective is given.

    Args:
        target_mask: True at the target positions (noised and scored), False at
            the context positions (kept clean, not scored); or ``None``, which
            is accepted (every valid position is a target).
        input_ids: The tokens the mask belongs to (only their shape is read).

    Raises:
        TypeError: ``target_mask`` is not a ``torch.bool`` tensor.
        ValueError: ``target_mask`` does not have the shape of ``input_ids``.
    """
    if target_mask is None:
        return
    if not isinstance(target_mask, Tensor) or target_mask.dtype != torch.bool:
        raise TypeError("target_mask must be a torch.bool tensor")
    if target_mask.shape != input_ids.shape:
        raise ValueError(
            f"target_mask must have the shape of input_ids {list(input_ids.shape)}, "
            f"got {list(target_mask.shape)}"
        )


def scored_positions(
    attention_mask: Tensor | None, target_mask: Tensor | None
) -> Tensor | None:
    """The positions a loss scores: those that are both valid and targets.

    Args:
        attention_mask: True at the valid positions (False at padding), or
            ``None`` (every position is valid).
        target_mask: True at the targets (False at context), or ``None``
            (every position is a target).

    Returns:
        The mask of the scored positions (True where scored): ``attention_mask &
        target_mask``, or whichever of the two is not ``None`` (that tensor
        itself, not a copy); ``None`` when both are ``None`` (every position is
        scored).
    """
    if target_mask is None:
        return attention_mask
    if attention_mask is None:
        return target_mask
    return attention_mask & target_mask


def keep_context(
    state: DiffusionState, x0: Tensor, target_mask: Tensor | None
) -> DiffusionState:
    """``state`` with the context positions restored to the clean tokens.

    An objective that keeps a context clean corrupts every position first and
    then calls this on the corrupted state, so the random numbers it draws do
    not depend on the target mask (a batch without context positions trains
    exactly as before). Only ``state.x`` changes; the state given is not
    modified.

    Args:
        state: The corrupted state.
        x0: The clean tokens, ``[B, L]`` (the shape of ``state.x``).
        target_mask: ``[B, L]`` bool, True at the targets and False at the
            context; or ``None`` (every position is a target).

    Returns:
        A copy of ``state`` whose ``x`` holds ``x0`` where ``target_mask`` is
        False, or ``state`` itself when ``target_mask`` is ``None``.
    """
    if target_mask is None:
        return state
    return dataclasses.replace(state, x=torch.where(target_mask, state.x, x0))


def reject_target_mask(objective: object, target_mask: Tensor | None, why: str) -> None:
    """Raise ``ValueError`` when an objective that cannot keep a context clean
    is given a target mask.

    An objective whose corruption cannot leave a position clean (a uniform or
    Gaussian process, for example) calls this at the start of ``forward``, so
    that a batch with context positions (labels of -100) is refused rather
    than trained with the context noised.

    Args:
        objective: The objective (for the message).
        target_mask: The target mask, or ``None`` (accepted).
        why: Why the objective cannot keep a context clean.
    """
    if target_mask is not None:
        raise ValueError(
            f"{type(objective).__name__} does not support a target mask (context "
            f"positions kept clean, labels of -100): {why}. Train it on batches "
            "whose every valid position is a target"
        )
