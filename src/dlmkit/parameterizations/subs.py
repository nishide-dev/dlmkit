"""The SUBS parameterization of MDLM."""

from typing import cast

from torch import Tensor

from dlmkit.functional.masked import subs_log_probs
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction


@register("subs")
class SUBSParameterization(Parameterization):
    """Turn logits into log-probabilities over clean tokens under SUBS.

    The mask token gets probability zero, and unmasked positions keep their
    current token with probability one (see
    :func:`dlmkit.functional.masked.subs_log_probs`). The id of the mask
    token is read from the process on every call (``process.mask_token_id``).

    Declares ``guarantees = ("zero_mask_probability", "positionwise")``: the
    mask token's log-probability is exactly ``-inf`` at masked positions, and
    the distribution there is a float32 log-softmax (finite logits keep it
    free of NaN); each position's prediction is computed from that position
    alone.
    """

    provides = ("log_probs",)
    requires = (HasMaskingSchedule,)
    guarantees = ("zero_mask_probability", "positionwise")

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        """Map logits ``[B, L, V]`` for tokens ``state.x`` to a prediction."""
        # `requires` guarantees the protocol; the cast is for the type checker.
        mask_token_id = cast(HasMaskingSchedule, process).mask_token_id
        return Prediction(log_probs=subs_log_probs(raw, state.x, mask_token_id))
