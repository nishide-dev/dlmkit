"""Today's composed ELF with the weights of the small checkpoint of
``tests/support/elf_checkpoint.py``, and the comparison with it."""

from pathlib import Path

import torch
from torch import Tensor

from dlmkit.models import DiffusionLanguageModel, ELFModel, ELFRepresentation
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.presets import elf_config
from tests.support.elf_checkpoint import (  # noqa: F401 - re-exported
    ENCODER,
    FIELDS,
    KERNELS,
    PUBLISHED,
    SIZES,
    SMALL,
    VOCAB,
    WIDTH,
    assert_same_encoder,
    calls,
    checkpoint,
    compare_predictions,
    know_the_small_names,
    random_tensors,
    save_encoder,
    settings,
    shapes,
    todays_name,
    tokens,
    write,
)


def composed(tensors: dict[str, Tensor], encoder: Path) -> DiffusionLanguageModel:
    """Today's composed ELF with the published tensors and the encoder."""
    options = {k: v for k, v in FIELDS.items() if k != "vocab_size"}
    model = DiffusionLanguageModel(
        elf_config(
            encoder=ENCODER, encoder_source=str(encoder), vocab_size=VOCAB, **options
        )
    )
    missing, unexpected = model.load_state_dict(
        {
            todays_name(name): value.t() if name in KERNELS.values() else value
            for name, value in tensors.items()
        },
        strict=False,
    )
    assert not unexpected
    assert missing and all(".encoder." in name for name in missing)
    model.load_referenced_weights()
    return model.eval()


def assert_same_predictions(
    model: ELF, reference: DiffusionLanguageModel, dtype: torch.dtype = torch.float32
) -> None:
    """The network's output, the encoder's states and the unembedding, bit for
    bit with the composed model's."""
    network, representation = reference.network, reference.representation
    assert isinstance(network, ELFModel)
    assert isinstance(representation, ELFRepresentation)
    compare_predictions(model, network, representation, dtype)
