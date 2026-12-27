"""The conversion of the published checkpoints that are not in transformers'
layout into the models with the publishers' names."""

import os
from typing import Any

from dlmkit.models.ddit.conversion_published_ddit import convert_sedd_checkpoint
from dlmkit.models.ddit.modeling_published_ddit import SEDD
from dlmkit.models.elf.conversion_elf import convert_elf_checkpoint
from dlmkit.models.elf.modeling_elf import ELF


def convert_checkpoint(
    name: str,
    path: str | os.PathLike[str],
    *,
    encoder: str | os.PathLike[str] | None = None,
    **encoder_options: Any,
) -> SEDD | ELF:
    """Convert a published checkpoint that transformers cannot read as it is.

    - ``"sedd-small"``: ``config.json`` and ``pytorch_model.bin`` of
      ``louaaron/sedd-small``, into :class:`~dlmkit.models.SEDD`. The size
      comes from ``config.json``; every tensor keeps its name and its bits.
    - ``"elf-b"``: ``config.yml`` and ``checkpoint_95085`` of
      ``embedded-language-flows/ELF-B-owt-torch``, into
      :class:`~dlmkit.models.ELF`. The moving average of the weights is read;
      165 of its 167 tensors keep their names and bits, and the two kernels
      stored as ``(in, out)`` are transposed into ``decode_proj.weight`` and
      ``unembedding.weight``. The T5-small encoder is not in the checkpoint: it
      is read from ``google-t5/t5-small`` at its pinned revision, or from
      ``encoder``.

    ``save_pretrained`` of the result writes a directory that
    ``AutoModel.from_pretrained`` reads (ELF's without the encoder, which is
    read from its source again). Every other supported checkpoint is in
    transformers' layout and is read with ``from_pretrained``
    (``docs/models/loading.md``).

    The settings and the tensors are checked against what the model implements.
    Nothing runs code from the checkpoint: the pickles are read with
    ``torch.load(weights_only=True)``.

    Args:
        name: ``"sedd-small"`` or ``"elf-b"``.
        path: The directory that holds the two files under their published
            names (for instance ``huggingface_hub.snapshot_download(...)``).
        encoder: For ``"elf-b"``, a local copy of the T5 encoder to read
            instead of its source.
        **encoder_options: For ``"elf-b"``, passed to the reading of the
            encoder (``token``, ``cache_dir``, ``local_files_only``, ...).

    Returns:
        The model, in eval mode, on the CPU in float32.

    Raises:
        OSError: If a file or the encoder cannot be read.
        TypeError: If ``encoder`` or options are given for ``"sedd-small"``, or
            a size in the settings is not an integer.
        ValueError: If ``name`` is another one, or the settings or the tensors
            do not fit the model.
    """
    if name == "sedd-small":
        given = [*(["encoder"] if encoder is not None else []), *encoder_options]
        if given:
            raise TypeError(f"{name!r} takes no options; got {', '.join(given)}")
        return convert_sedd_checkpoint(path)
    if name == "elf-b":
        return convert_elf_checkpoint(path, encoder=encoder, **encoder_options)
    raise ValueError(
        "convert_checkpoint converts only 'sedd-small' and 'elf-b', got "
        f"{name!r}; every other supported checkpoint is read as it is with "
        "from_pretrained, for instance AutoModel.from_pretrained(<repository or "
        "directory>) after import dlmkit.models"
    )
