"""The base class of parameterizations."""

from abc import ABC, abstractmethod

from torch import Tensor, nn

from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import Component
from dlmkit.types import DiffusionState, Prediction


class Parameterization(Component, nn.Module, ABC):
    """Turn the raw output of a network into a ``Prediction``.

    The bound method's ``predict`` calls it as ``parameterization(raw, state,
    process=model.process)``, through ``nn.Module.__call__``, so hooks run.
    Subclasses implement ``forward``; one that defines ``__init__`` calls
    ``super().__init__()`` first, as every ``nn.Module`` does. A
    parameterization is a submodule of the model: its parameters and buffers,
    if any, are saved with the model and follow ``.to()``, ``train()`` and
    ``eval()``.

    The process is passed on every call, so settings that the process holds
    (the mask token, the schedule) are read from it rather than copied into
    the parameterization. Read only the attributes and methods of the
    protocols declared in ``requires``, do not change the process, and do not
    keep it as an attribute: it would become a submodule of the
    parameterization, its weights would appear twice in the state dict, and a
    later ``model.process = ...`` would not reach it.

    Attributes:
        provides: The fields of ``Prediction`` that ``forward`` fills, as a
            tuple. Objectives and samplers list the fields they read in
            ``requires_prediction``, and the two are compared before training
            or sampling starts; the bound method's ``predict`` rejects a prediction
            that lacks a field listed here.
        requires: Capability protocols the process must satisfy, as for
            objectives and samplers; :func:`dlmkit.protocols.check_components`
            checks them.
        guarantees: Names of properties that the prediction has, for the
            components whose correctness depends on them; the shape is
            checked like that of ``provides`` (``TypeError`` for a
            non-tuple, ``ValueError`` for an unknown name). Two names:

            - ``"zero_mask_probability"``: when the process satisfies
              ``HasMaskingSchedule``, at every masked position (``state.x ==
              process.mask_token_id``) ``log_probs[..., mask_token_id]`` is
              exactly ``-inf``, and the distribution there is float32 or
              float64, has no NaN and is normalized within rounding. Nothing
              is promised at other positions. Declare it to combine a
              parameterization with an absorbing process and the components
              of the discrete diffusion family.
            - ``"positionwise"``: the prediction at each position is
              computed from the raw output and the state's ``x``, time and
              validity at that position alone, and from values of the
              process that are constants or functions applied to the time
              element by element; the structure, the position ids,
              ``self_condition``, ``target_time``, ``clean_tokens`` and
              ``log_snr`` are not read (the cached call passes a state
              without them). The cache of a
              clean prefix (``model.predict(state, cache=...)``) requires
              it. It is read with the rule of the network's capabilities: it
              holds for the class that declares it on itself (a class
              attribute or a property), and a subclass that overrides
              ``forward`` loses it unless it declares it again; an instance
              attribute does not declare it
              (:func:`dlmkit.protocols.declared_guarantees`).

    These three are the only declarations of a parameterization.
    ``requires_representation`` and ``requires_prediction`` are reserved:
    :func:`dlmkit.protocols.check_components` raises ``TypeError`` for a
    parameterization that defines either. Each declaration is a tuple,
    usually set on the class; set it on the instance in ``__init__`` when it
    depends on the configuration (except ``"positionwise"``, which counts only
    on the class). Do not
    annotate it ``ClassVar`` in a subclass: type checkers reject a class
    variable that overrides it.
    """

    provides: tuple[str, ...] = ()
    requires: tuple[type, ...] = ()
    guarantees: tuple[str, ...] = ()

    @abstractmethod
    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        """Map the raw output for ``state`` to a prediction.

        Args:
            raw: The network's output for ``state``.
            state: The state the network was given.
            process: The model's process at the time of the call.
        """
