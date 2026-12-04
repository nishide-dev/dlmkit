"""The base class of objectives, and what an objective needs of the model."""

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
    def representation(self) -> object | None: ...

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
    """

    requires: tuple[type, ...] = ()
    requires_representation: tuple[type, ...] = ()
    requires_prediction: tuple[str, ...] = ()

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
    ) -> LossOutput:
        """Return the loss of ``model`` on a batch of clean token sequences.

        Args:
            model: The model being trained (see :class:`DenoisingModel`).
            input_ids: Clean token ids, ``[B, L]`` long.
            attention_mask: ``[B, L]`` bool, True at valid (non-padding)
                positions; ``None`` when every position is valid.
            generator: Random number generator for the times and the
                corruption. It does not control dropout in the network, which
                draws from the global random state.
        """
