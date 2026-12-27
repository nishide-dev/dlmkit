"""The composed form of the class-conditional model of
``tests/support/class_conditional.py``."""

import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from tests.support.class_conditional import (  # noqa: F401 - re-exported
    LENGTH,
    LETTERS,
    MASK,
    LabeledMDLM,
    LabeledSampler,
    LabeledState,
    LabelNetConfig,
    letters,
    second_letter_accuracy,
)


def conditional_model() -> DiffusionLanguageModel:
    """A fresh model: the masked-diffusion preset with the network and the
    objective above."""
    torch.manual_seed(0)
    return DiffusionLanguageModel(
        mdlm_config(network=LabelNetConfig(), objective=LabeledMDLM())
    )
